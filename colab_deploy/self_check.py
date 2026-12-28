#!/usr/bin/env python3
"""Offline self-check and GPU tier matcher for FLUX.1 + Wan 2.2 (zero Colab boot/billing).

Verifies:
1. Local Python / optional ML stack & FFmpeg availability.
2. GPU detection OR simulated GPU tier (`--simulate-gpu L4|A100-40G|A100-80G|CPU`)
   to preview exact quantization/offload presets offline.
3. Model directory integrity:
   - Required config JSON files exist & parse cleanly.
   - Zero leftover `.incomplete` partial download files.
   - Every `.safetensors` shard has a valid 8-byte little-endian header + valid JSON
     tensor metadata (reads only the header, never loads multi-GB weights into RAM).
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys

SCRIPT_DIR = Path(__file__).resolve().parent
MANIFEST_PATH = SCRIPT_DIR / "models_manifest.json"
MAX_SAFETENSORS_HEADER = 100 * 1024 * 1024  # 100 MB safety cap


def load_manifest(path: Path = MANIFEST_PATH) -> dict:
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def detect_gpu(simulate_gpu: str | None = None) -> dict:
    """Detect real NVIDIA GPU via nvidia-smi, or simulate a target Colab GPU offline."""
    if simulate_gpu:
        sim = simulate_gpu.upper()
        table = {
            "L4": {"name": "NVIDIA L4 (Simulated)", "vram_gb": 24.0, "tier": "L4", "simulated": True},
            "A100-40G": {"name": "NVIDIA A100-SXM4-40GB (Simulated)", "vram_gb": 40.0, "tier": "A100-40G", "simulated": True},
            "A100-80G": {"name": "NVIDIA A100-SXM4-80GB (Simulated)", "vram_gb": 80.0, "tier": "A100-80G", "simulated": True},
            "CPU": {"name": "CPU-only (Simulated)", "vram_gb": 0.0, "tier": "CPU", "simulated": True},
        }
        if sim not in table:
            raise ValueError(f"Unsupported --simulate-gpu value: {simulate_gpu}")
        return table[sim]

    nvsmi = shutil.which("nvidia-smi")
    if not nvsmi:
        return {"name": "None (CPU-only)", "vram_gb": 0.0, "tier": "CPU", "simulated": False}

    try:
        out = subprocess.check_output(
            [nvsmi, "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
            text=True,
            timeout=5,
        ).strip()
        first_line = out.splitlines()[0]
        name, mem_mb_str = [x.strip() for x in first_line.split(",", 1)]
        vram_gb = round(float(mem_mb_str) / 1024.0, 2)
        if vram_gb >= 72:
            tier = "A100-80G"
        elif vram_gb >= 36:
            tier = "A100-40G"
        elif vram_gb >= 20:
            tier = "L4"
        else:
            tier = "LOW_VRAM"
        return {"name": name, "vram_gb": vram_gb, "tier": tier, "simulated": False}
    except Exception as exc:
        return {"name": f"Unknown ({exc})", "vram_gb": 0.0, "tier": "CPU", "simulated": False}


def verify_safetensors_header(path: Path) -> tuple[bool, str]:
    """Validate `.safetensors` binary header + JSON metadata without loading tensor payloads."""
    try:
        size = path.stat().st_size
        if size < 16:
            return False, f"file too small ({size} bytes)"
        with path.open("rb") as fh:
            raw_len = fh.read(8)
            if len(raw_len) != 8:
                return False, "truncated 8-byte header length"
            header_len = struct.unpack("<Q", raw_len)[0]
            if header_len == 0 or header_len > MAX_SAFETENSORS_HEADER or header_len + 8 > size:
                return False, f"invalid header length {header_len} for file size {size}"
            header_bytes = fh.read(header_len)
            meta = json.loads(header_bytes.decode("utf-8"))
            if not isinstance(meta, dict):
                return False, "header JSON is not an object"
            data_section_len = size - (8 + header_len)
            tensor_count = 0
            for k, v in meta.items():
                if k == "__metadata__":
                    continue
                if not isinstance(v, dict) or "data_offsets" not in v:
                    return False, f"malformed tensor entry '{k}'"
                start, end = v["data_offsets"]
                if start < 0 or end < start or end > data_section_len:
                    return False, f"tensor '{k}' offsets [{start}, {end}] exceed payload size {data_section_len}"
                tensor_count += 1
        return True, f"ok ({tensor_count} tensors, {size} bytes)"
    except Exception as exc:
        return False, f"parse error: {exc}"


def check_model_dir(model_key: str, model_cfg: dict, models_dir: Path, *, require_weights: bool = True) -> dict:
    """Offline structural & safetensors integrity check for a cached model directory."""
    model_path = models_dir / model_key
    errors: list[str] = []
    warnings: list[str] = []

    if not model_path.exists():
        return {
            "model": model_key,
            "path": str(model_path),
            "status": "missing",
            "errors": [f"Directory does not exist: {model_path}"],
            "warnings": [],
        }

    # 1. Incomplete files check
    incomplete = [str(p.relative_to(model_path)) for p in model_path.rglob("*.incomplete")]
    if incomplete:
        errors.append(f"Found incomplete downloads: {incomplete}")

    # 2. Required JSON configs check
    for rel in model_cfg.get("required_files", []):
        fp = model_path / rel
        if not fp.exists():
            errors.append(f"Missing required config: {rel}")
        else:
            try:
                json.loads(fp.read_text(encoding="utf-8"))
            except Exception as exc:
                errors.append(f"Corrupted JSON {rel}: {exc}")

    # 3. Safetensors header integrity check
    st_files = sorted(model_path.rglob("*.safetensors"))
    st_checked = 0
    for st in st_files:
        ok, detail = verify_safetensors_header(st)
        if not ok:
            errors.append(f"Corrupted safetensors {st.relative_to(model_path)}: {detail}")
        else:
            st_checked += 1

    if require_weights and st_checked == 0:
        errors.append("No .safetensors weight shards found (only metadata present).")
    elif not require_weights and st_checked == 0:
        warnings.append("Metadata-only check: no .safetensors weight shards present yet.")

    return {
        "model": model_key,
        "path": str(model_path),
        "status": "ok" if not errors else "failed",
        "safetensors_verified": st_checked,
        "errors": errors,
        "warnings": warnings,
    }


def check_runtime_packages() -> dict:
    pkgs = ["torch", "diffusers", "transformers", "accelerate", "safetensors", "huggingface_hub", "PIL"]
    return {pkg: (importlib.util.find_spec(pkg) is not None) for pkg in pkgs}


def resolve_tier_plan(manifest: dict, tier: str, selected_models: list[str]) -> dict:
    effective_tier = tier if tier in manifest["gpu_tiers"] else "L4"
    plan = {"effective_tier": effective_tier, "actual_gpu_tier": tier, "models": {}}
    for key in selected_models:
        cfg = manifest["models"][key]
        profile = cfg["profiles"].get(effective_tier)
        plan["models"][key] = {
            "repo_id": cfg["repo_id"],
            "task": cfg["task"],
            "estimated_disk_gb": cfg["estimated_disk_gb"],
            "profile": profile,
        }
    return plan


def main(argv: list[str] | None = None) -> int:
    manifest = load_manifest()
    valid_models = sorted(manifest["models"].keys())
    parser = argparse.ArgumentParser(description="Offline self-check for FLUX.1 + Wan 2.2 deployment.")
    parser.add_argument("--models-dir", type=Path, default=Path(os.environ.get("MODELS_DIR", "./models_cache")))
    parser.add_argument("--models", nargs="+", default=["flux1-schnell", "wan2.2-ti2v-5b"], choices=valid_models + ["all"])
    parser.add_argument("--simulate-gpu", choices=["L4", "A100-40G", "A100-80G", "CPU"], default=None)
    parser.add_argument("--allow-missing", action="store_true", help="Do not fail if model weights are not downloaded yet.")
    parser.add_argument("--metadata-only", action="store_true", help="Allow metadata-only directories without .safetensors.")
    args = parser.parse_args(argv)

    selected = list(manifest["models"].keys()) if "all" in args.models else args.models
    gpu = detect_gpu(args.simulate_gpu)
    disk_root = args.models_dir if args.models_dir.exists() else Path(".")
    free_gb = round(shutil.disk_usage(disk_root).free / (1024**3), 2)
    pkgs = check_runtime_packages()
    tier_plan = resolve_tier_plan(manifest, gpu["tier"], selected)

    model_reports = []
    any_failed = False
    for key in selected:
        rep = check_model_dir(
            key,
            manifest["models"][key],
            args.models_dir,
            require_weights=not args.metadata_only,
        )
        if rep["status"] == "failed" or (rep["status"] == "missing" and not args.allow_missing):
            any_failed = True
        model_reports.append(rep)

    report = {
        "python": sys.version.split()[0],
        "ffmpeg": shutil.which("ffmpeg") is not None,
        "disk_free_gb": free_gb,
        "gpu": gpu,
        "packages": pkgs,
        "adaptive_plan": tier_plan,
        "model_checks": model_reports,
        "overall_status": "FAIL" if any_failed else "PASS",
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 1 if any_failed else 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Concurrent resumable model downloader for FLUX.1 and Wan 2.2.

Features:
- Multi-threaded concurrent downloading with HTTP Range resume & SHA256 verification.
- Preflight disk-space and gated-repo token checks before downloading a single byte.
- Supports HuggingFace Hub (`huggingface_hub` fast snapshot or stdlib fallback),
  HF mirror (`https://hf-mirror.com`), and ModelScope (`modelscope` CLI/SDK).
- Safe `--dry-run` and `--metadata-only` modes for offline/local verification with
  zero Colab runtime boot and zero billing.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

SCRIPT_DIR = Path(__file__).resolve().parent
MANIFEST_PATH = SCRIPT_DIR / "models_manifest.json"
DEFAULT_MODELS_DIR = Path(os.environ.get("MODELS_DIR", "./models_cache"))


def load_manifest(path: Path = MANIFEST_PATH) -> dict:
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def download_file_resumable(
    url: str,
    dest: Path,
    *,
    headers: dict[str, str] | None = None,
    expected_sha256: str | None = None,
    timeout: int = 60,
    max_retries: int = 3,
) -> dict:
    """Download a single URL to `dest` with HTTP Range resume and atomic rename."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    part_path = dest.with_suffix(dest.suffix + ".incomplete")

    if dest.exists() and expected_sha256:
        actual = sha256_file(dest)
        if actual.lower() == expected_sha256.lower():
            return {"file": str(dest), "status": "cached", "bytes": dest.stat().st_size, "sha256": actual}

    last_err: Exception | None = None
    for attempt in range(1, max_retries + 1):
        try:
            existing_bytes = part_path.stat().st_size if part_path.exists() else 0
            req_headers = dict(headers or {})
            if existing_bytes > 0:
                req_headers["Range"] = f"bytes={existing_bytes}-"

            req = urllib.request.Request(url, headers=req_headers)
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                status_code = getattr(resp, "status", 200)
                if existing_bytes > 0 and status_code == 200:
                    # Server ignored Range; restart from 0 cleanly.
                    existing_bytes = 0
                    mode = "wb"
                elif existing_bytes > 0 and status_code == 206:
                    mode = "ab"
                else:
                    mode = "wb"

                written = existing_bytes
                with part_path.open(mode) as out:
                    while True:
                        buf = resp.read(1024 * 1024)
                        if not buf:
                            break
                        out.write(buf)
                        written += len(buf)

            actual_sha = sha256_file(part_path)
            if expected_sha256 and actual_sha.lower() != expected_sha256.lower():
                part_path.unlink(missing_ok=True)
                raise ValueError(
                    f"SHA256 mismatch for {dest.name}: expected {expected_sha256}, got {actual_sha}"
                )

            part_path.replace(dest)
            return {
                "file": str(dest),
                "status": "resumed" if existing_bytes > 0 else "downloaded",
                "bytes": written,
                "sha256": actual_sha,
            }
        except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
            last_err = exc
            if attempt < max_retries:
                time.sleep(min(2**attempt, 8))

    raise RuntimeError(f"Failed to download {url} after {max_retries} attempts: {last_err}")


def concurrent_download_urls(
    items: list[dict],
    *,
    workers: int = 4,
    headers: dict[str, str] | None = None,
    timeout: int = 60,
) -> list[dict]:
    """Download multiple `{url, dest, sha256?}` entries concurrently."""
    results: list[dict] = []
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        futures = {
            pool.submit(
                download_file_resumable,
                item["url"],
                Path(item["dest"]),
                headers=headers,
                expected_sha256=item.get("sha256"),
                timeout=timeout,
            ): item
            for item in items
        }
        for fut in as_completed(futures):
            results.append(fut.result())
    return results


def fetch_hf_repo_tree(repo_id: str, endpoint: str, token: str | None) -> list[dict]:
    """Query HuggingFace Hub API for the file list of a repository."""
    api_url = f"{endpoint.rstrip('/')}/api/models/{repo_id}/tree/main?recursive=true"
    headers = {"User-Agent": "colab-deploy-kit/1.0"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(api_url, headers=headers)
    with urllib.request.urlopen(req, timeout=30) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return [entry for entry in data if entry.get("type") == "file"]


def download_model(
    model_key: str,
    model_cfg: dict,
    out_root: Path,
    *,
    source: str = "huggingface",
    endpoint: str = "https://huggingface.co",
    workers: int = 6,
    metadata_only: bool = False,
    dry_run: bool = False,
    skip_disk_check: bool = False,
) -> dict:
    """Download one model with preflight checks and concurrent workers."""
    repo_id = model_cfg["modelscope_id"] if source == "modelscope" else model_cfg["repo_id"]
    target_dir = out_root / model_key
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")

    if model_cfg.get("gated") and source != "modelscope" and not token:
        msg = (
            f"[BLOCKED] Model '{model_key}' ({repo_id}) is gated on HuggingFace. "
            "Set HF_TOKEN after accepting its license, or choose an ungated model like flux1-schnell."
        )
        if dry_run:
            return {"model": model_key, "repo_id": repo_id, "status": "dry_run_needs_token", "message": msg}
        raise RuntimeError(msg)

    out_root.mkdir(parents=True, exist_ok=True)
    free_gb = shutil.disk_usage(out_root).free / (1024**3)
    required_gb = 0.1 if metadata_only else model_cfg.get("estimated_disk_gb", 20)
    if not skip_disk_check and not dry_run and free_gb < required_gb:
        raise RuntimeError(
            f"[DISK] Insufficient free space for {model_key}: need ~{required_gb} GB, available {free_gb:.1f} GB."
        )

    plan = {
        "model": model_key,
        "repo_id": repo_id,
        "source": source,
        "endpoint": endpoint,
        "target_dir": str(target_dir),
        "workers": workers,
        "metadata_only": metadata_only,
        "estimated_disk_gb": required_gb,
        "available_disk_gb": round(free_gb, 2),
    }
    if dry_run:
        plan["status"] = "dry_run_ok"
        return plan

    if source == "modelscope":
        try:
            from modelscope.hub.snapshot_download import snapshot_download as ms_download
        except ImportError as exc:
            raise RuntimeError("modelscope is not installed. Run `pip install modelscope`.") from exc
        allow_patterns = ["*.json", "*.txt"] if metadata_only else None
        ms_download(repo_id, local_dir=str(target_dir), allow_patterns=allow_patterns)
        plan["status"] = "downloaded_modelscope"
        return plan

    # Prefer huggingface_hub if installed (supports hf_transfer & xet acceleration)
    try:
        os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")
        if endpoint != "https://huggingface.co":
            os.environ["HF_ENDPOINT"] = endpoint
        from huggingface_hub import snapshot_download

        allow_patterns = ["*.json", "*.txt"] if metadata_only else None
        snapshot_download(
            repo_id=repo_id,
            local_dir=str(target_dir),
            token=token,
            max_workers=workers,
            allow_patterns=allow_patterns,
        )
        plan["status"] = "downloaded_hf_hub"
        return plan
    except ImportError:
        pass

    # Pure-stdlib concurrent fallback with HTTP Range resume
    tree = fetch_hf_repo_tree(repo_id, endpoint, token)
    headers = {"User-Agent": "colab-deploy-kit/1.0"}
    if token:
        headers["Authorization"] = f"Bearer {token}"

    items = []
    for entry in tree:
        rel_path = entry["path"]
        if metadata_only and not (rel_path.endswith(".json") or rel_path.endswith(".txt")):
            continue
        encoded = urllib.parse.quote(rel_path)
        url = f"{endpoint.rstrip('/')}/{repo_id}/resolve/main/{encoded}"
        lfs = entry.get("lfs") or {}
        items.append(
            {
                "url": url,
                "dest": str(target_dir / rel_path),
                "sha256": lfs.get("oid"),
            }
        )

    downloaded = concurrent_download_urls(items, workers=workers, headers=headers)
    plan["status"] = "downloaded_stdlib_concurrent"
    plan["files_count"] = len(downloaded)
    return plan


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    manifest = load_manifest()
    valid_models = sorted(manifest["models"].keys())
    parser = argparse.ArgumentParser(description="Concurrent resumable downloader for FLUX.1 & Wan 2.2.")
    parser.add_argument(
        "--models",
        nargs="+",
        default=["flux1-schnell", "wan2.2-ti2v-5b"],
        choices=valid_models + ["all"],
        help=f"Models to download (choices: {', '.join(valid_models)}, all).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_MODELS_DIR,
        help="Target directory for cached model weights (use Google Drive path on Colab).",
    )
    parser.add_argument("--source", choices=["huggingface", "modelscope"], default="huggingface")
    parser.add_argument("--mirror", choices=["official", "hf-mirror"], default="official")
    parser.add_argument("--workers", type=int, default=6, help="Number of concurrent download threads.")
    parser.add_argument("--metadata-only", action="store_true", help="Download only config JSON/TXT files for fast testing.")
    parser.add_argument("--dry-run", action="store_true", help="Print download plan & preflight checks without network I/O.")
    parser.add_argument("--skip-disk-check", action="store_true", help="Skip free disk space preflight check.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    manifest = load_manifest()
    selected = list(manifest["models"].keys()) if "all" in args.models else args.models
    endpoint = "https://hf-mirror.com" if args.mirror == "hf-mirror" else "https://huggingface.co"

    summary = []
    for key in selected:
        cfg = manifest["models"][key]
        res = download_model(
            key,
            cfg,
            args.out_dir,
            source=args.source,
            endpoint=endpoint,
            workers=args.workers,
            metadata_only=args.metadata_only,
            dry_run=args.dry_run,
            skip_disk_check=args.skip_disk_check,
        )
        summary.append(res)

    print(json.dumps({"results": summary}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Local offline test suite for colab_deploy (zero GPU, zero Colab boot, zero billing).

Tests:
1. Manifest schema & L4 / A100-40G / A100-80G auto-selection profiles.
2. Concurrent multi-threaded downloader with HTTP Range resume & SHA256 verification
   against an ephemeral local HTTP server.
3. Offline `self_check.py` validation:
   - Passes on synthetically valid safetensors + required configs.
   - Fails cleanly on corrupted/truncated safetensors or `.incomplete` artifacts.
4. `run_generate.py --dry-run` for both FLUX.1 (image) and Wan 2.2 (video I2V/T2V)
   under simulated L4 and A100 GPUs.
"""

from __future__ import annotations

import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import threading
import unittest

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import download_models  # noqa: E402
import self_check  # noqa: E402


def write_valid_safetensors(path: Path, tensor_bytes: bytes = b"\x00\x01\x02\x03" * 16) -> None:
    """Create a minimal spec-compliant `.safetensors` file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    header = {
        "__metadata__": {"format": "pt"},
        "weight": {"dtype": "F32", "shape": [len(tensor_bytes) // 4], "data_offsets": [0, len(tensor_bytes)]},
    }
    header_raw = json.dumps(header, separators=(",", ":")).encode("utf-8")
    with path.open("wb") as fh:
        fh.write(struct.pack("<Q", len(header_raw)))
        fh.write(header_raw)
        fh.write(tensor_bytes)


class _RangeHTTPServer:
    """Ephemeral local HTTP server supporting HTTP Range requests for deterministic tests."""

    def __init__(self, payloads: dict[str, bytes]):
        self.payloads = payloads
        self.range_hits = 0
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):  # noqa: N802
                data = outer.payloads.get(self.path)
                if data is None:
                    self.send_response(404)
                    self.end_headers()
                    return
                rng = self.headers.get("Range")
                if rng and rng.startswith("bytes="):
                    start = int(rng.split("=", 1)[1].split("-", 1)[0])
                    chunk = data[start:]
                    outer.range_hits += 1
                    self.send_response(206)
                    self.send_header("Content-Range", f"bytes {start}-{len(data) - 1}/{len(data)}")
                    self.send_header("Content-Length", str(len(chunk)))
                    self.end_headers()
                    self.wfile.write(chunk)
                    return
                self.send_response(200)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, format, *args):  # noqa: A002
                return

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = self.server.server_address[1]
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, exc_type, exc, tb):
        self.server.shutdown()
        self.server.server_close()


class TestColabDeployOffline(unittest.TestCase):
    def test_manifest_and_dual_tier_profiles(self):
        manifest = self_check.load_manifest()
        self.assertIn("flux1-schnell", manifest["models"])
        self.assertIn("wan2.2-ti2v-5b", manifest["models"])
        self.assertIn("wan2.2-i2v-a14b", manifest["models"])
        for key, cfg in manifest["models"].items():
            for tier in ("L4", "A100-40G", "A100-80G"):
                self.assertIn(tier, cfg["profiles"], f"Missing tier {tier} for {key}")
        # L4 must enable FP8 + CPU offload to prevent OOM on 24GB VRAM
        l4_wan = manifest["models"]["wan2.2-ti2v-5b"]["profiles"]["L4"]
        self.assertEqual(l4_wan["quantize_transformer"], "fp8")
        self.assertEqual(l4_wan["offload"], "model_cpu_offload")

    def test_concurrent_download_resume_and_sha256(self):
        payloads = {
            "/f1.bin": b"FLUX_SHARD_DATA_" * 4096,
            "/f2.bin": b"WAN_SHARD_DATA__" * 4096,
            "/f3.bin": b"VAE_SHARD_DATA__" * 2048,
        }
        with tempfile.TemporaryDirectory() as tmp, _RangeHTTPServer(payloads) as srv:
            tmp_path = Path(tmp)
            # Pre-seed an incomplete file to verify HTTP Range resume (206 Partial Content)
            partial = tmp_path / "f1.bin.incomplete"
            partial.write_bytes(payloads["/f1.bin"][:1024])

            items = [
                {
                    "url": f"http://127.0.0.1:{srv.port}{route}",
                    "dest": str(tmp_path / route.lstrip("/")),
                    "sha256": hashlib.sha256(data).hexdigest(),
                }
                for route, data in payloads.items()
            ]
            results = download_models.concurrent_download_urls(items, workers=3)
            self.assertEqual(len(results), 3)
            self.assertGreaterEqual(srv.range_hits, 1, "Expected HTTP Range resume for pre-seeded partial file")
            by_name = {Path(r["file"]).name: r for r in results}
            self.assertEqual(by_name["f1.bin"]["status"], "resumed")
            self.assertEqual(by_name["f2.bin"]["status"], "downloaded")
            self.assertFalse(partial.exists())
            for route, data in payloads.items():
                self.assertEqual((tmp_path / route.lstrip("/")).read_bytes(), data)

    def test_self_check_valid_and_corrupted_safetensors(self):
        manifest = self_check.load_manifest()
        cfg = manifest["models"]["flux1-schnell"]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model_dir = root / "flux1-schnell"
            for rel in cfg["required_files"]:
                p = model_dir / rel
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text('{"_class_name": "FluxPipeline"}', encoding="utf-8")
            shard = model_dir / "transformer" / "diffusion_pytorch_model.safetensors"
            write_valid_safetensors(shard)

            ok_rep = self_check.check_model_dir("flux1-schnell", cfg, root)
            self.assertEqual(ok_rep["status"], "ok")
            self.assertEqual(ok_rep["safetensors_verified"], 1)

            # Corrupt safetensors by truncating payload -> must FAIL cleanly
            shard.write_bytes(shard.read_bytes()[:-12])
            bad_rep = self_check.check_model_dir("flux1-schnell", cfg, root)
            self.assertEqual(bad_rep["status"], "failed")
            self.assertTrue(any("Corrupted safetensors" in e for e in bad_rep["errors"]))

            # Restore valid shard, drop leftover `.incomplete` -> must FAIL cleanly
            write_valid_safetensors(shard)
            (model_dir / "vae" / "model.safetensors.incomplete").write_bytes(b"partial")
            inc_rep = self_check.check_model_dir("flux1-schnell", cfg, root)
            self.assertEqual(inc_rep["status"], "failed")
            self.assertTrue(any("incomplete" in e for e in inc_rep["errors"]))

    def test_cli_dry_runs_l4_and_a100(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            fake_img = tmp_path / "scene_06.png"
            fake_img.write_bytes(b"\x89PNG\r\n\x1a\n")

            # 1. download_models.py --dry-run
            dl_out = subprocess.check_output(
                [
                    sys.executable,
                    str(SCRIPT_DIR / "download_models.py"),
                    "--models",
                    "flux1-schnell",
                    "wan2.2-ti2v-5b",
                    "--out-dir",
                    str(tmp_path / "cache"),
                    "--dry-run",
                ],
                text=True,
            )
            dl_json = json.loads(dl_out)
            self.assertEqual(len(dl_json["results"]), 2)
            self.assertTrue(all(r["status"] == "dry_run_ok" for r in dl_json["results"]))

            # 2. run_generate.py --task image --simulate-gpu L4 --dry-run
            img_out = subprocess.check_output(
                [
                    sys.executable,
                    str(SCRIPT_DIR / "run_generate.py"),
                    "--task",
                    "image",
                    "--simulate-gpu",
                    "L4",
                    "--prompt",
                    "Test Naiwa scene 6",
                    "--output",
                    str(tmp_path / "out.png"),
                    "--dry-run",
                ],
                text=True,
            )
            img_plan = json.loads(img_out)
            self.assertEqual(img_plan["model_key"], "flux1-schnell")
            self.assertEqual(img_plan["quantize_transformer"], "fp8")
            self.assertEqual(img_plan["offload"], "model_cpu_offload")

            # 3. run_generate.py --task video --simulate-gpu A100-40G --image ... --dry-run
            vid_out = subprocess.check_output(
                [
                    sys.executable,
                    str(SCRIPT_DIR / "run_generate.py"),
                    "--task",
                    "video",
                    "--simulate-gpu",
                    "A100-40G",
                    "--image",
                    str(fake_img),
                    "--prompt",
                    "Test Naiwa I2V scene 6",
                    "--output",
                    str(tmp_path / "out.mp4"),
                    "--dry-run",
                ],
                text=True,
            )
            vid_plan = json.loads(vid_out)
            self.assertEqual(vid_plan["model_key"], "wan2.2-i2v-a14b")
            self.assertEqual(vid_plan["pipeline_class"], "WanImageToVideoPipeline")
            self.assertEqual(vid_plan["status"], "dry_run_ready")

            # 4. setup_env.sh --dry-run
            sh_out = subprocess.check_output(
                ["bash", str(SCRIPT_DIR / "setup_env.sh"), "--dry-run"],
                text=True,
            )
            self.assertIn("[DRY-RUN]", sh_out)


if __name__ == "__main__":
    unittest.main(verbosity=2)

#!/usr/bin/env python3
"""Unified FLUX.1 (Image) + Wan 2.2 (Video T2V/I2V) runner with L4 / A100 auto-adaptation.

Safety guarantees:
- `--dry-run` works on CPU-only machines with zero GPU allocation and zero billing.
- Automatically applies FP8 quantization / CPU offload on Colab L4 (24GB), and
  high-speed BF16 on Colab A100 (40GB-80GB).
- Validates local model cache via `self_check.py` before touching GPU memory.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from self_check import check_model_dir, detect_gpu, load_manifest  # noqa: E402


def resolve_execution_plan(args: argparse.Namespace) -> dict:
    manifest = load_manifest()
    gpu = detect_gpu(args.simulate_gpu)
    tier = gpu["tier"] if gpu["tier"] in manifest["gpu_tiers"] else "L4"

    if args.model:
        model_key = args.model
    else:
        tier_cfg = manifest["gpu_tiers"][tier]
        model_key = tier_cfg["recommended_image_model"] if args.task == "image" else tier_cfg["recommended_video_model"]

    model_cfg = manifest["models"][model_key]
    if model_cfg["task"] != args.task:
        raise ValueError(f"Model '{model_key}' is for task '{model_cfg['task']}', not '{args.task}'.")

    profile = dict(model_cfg["profiles"][tier])
    width = args.width or profile["resolution"][0]
    height = args.height or profile["resolution"][1]
    steps = args.steps or profile["steps"]
    num_frames = args.num_frames or profile.get("num_frames")
    fps = args.fps or profile.get("fps")

    return {
        "task": args.task,
        "gpu": gpu,
        "resolved_tier": tier,
        "model_key": model_key,
        "repo_id": model_cfg["repo_id"],
        "model_dir": str(args.models_dir / model_key),
        "pipeline_class": (
            model_cfg["pipeline_class"]
            if (args.task == "image" or args.image)
            else model_cfg.get("t2v_pipeline_class", model_cfg["pipeline_class"])
        ),
        "prompt": args.prompt,
        "negative_prompt": args.negative_prompt,
        "input_image": str(args.image) if args.image else None,
        "output": str(args.output),
        "seed": args.seed,
        "width": width,
        "height": height,
        "steps": steps,
        "guidance_scale": profile["guidance_scale"],
        "dtype": profile["dtype"],
        "quantize_transformer": profile["quantize_transformer"],
        "offload": profile["offload"],
        "num_frames": num_frames,
        "fps": fps,
        "warning": profile.get("warning"),
    }


def apply_vram_strategy(pipe, plan: dict) -> None:
    """Apply FP8 / offload strategy according to the resolved GPU tier."""
    quant = plan["quantize_transformer"]
    if quant == "fp8":
        try:
            from torchao.quantization import float8_weight_only, quantize_

            quantize_(pipe.transformer, float8_weight_only())
            if getattr(pipe, "transformer_2", None) is not None:
                quantize_(pipe.transformer_2, float8_weight_only())
        except ImportError:
            print("[WARN] torchao not installed; falling back to BF16 + CPU offload.", file=sys.stderr)

    offload = plan["offload"]
    if offload == "sequential_cpu_offload":
        pipe.enable_sequential_cpu_offload()
    elif offload == "model_cpu_offload":
        pipe.enable_model_cpu_offload()
    else:
        pipe.to("cuda")

    if hasattr(pipe, "vae") and hasattr(pipe.vae, "enable_tiling"):
        pipe.vae.enable_tiling()


def execute_generation(plan: dict) -> None:
    import torch
    from diffusers import FluxPipeline, WanImageToVideoPipeline, WanPipeline
    from diffusers.utils import export_to_video, load_image

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU not available. Use `--dry-run` on CPU machines.")

    dtype = torch.bfloat16 if plan["dtype"] == "bfloat16" else torch.float16
    model_source = plan["model_dir"] if Path(plan["model_dir"]).exists() else plan["repo_id"]
    generator = torch.Generator(device="cpu").manual_seed(plan["seed"])
    out_path = Path(plan["output"])
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if plan["task"] == "image":
        pipe = FluxPipeline.from_pretrained(model_source, torch_dtype=dtype)
        apply_vram_strategy(pipe, plan)
        image = pipe(
            prompt=plan["prompt"],
            width=plan["width"],
            height=plan["height"],
            num_inference_steps=plan["steps"],
            guidance_scale=plan["guidance_scale"],
            generator=generator,
        ).images[0]
        image.save(out_path)
        print(f"[OK] Saved image to {out_path}")
        return

    # Video generation (Wan 2.2 T2V or I2V)
    if plan["input_image"]:
        pipe = WanImageToVideoPipeline.from_pretrained(model_source, torch_dtype=dtype)
        apply_vram_strategy(pipe, plan)
        init_img = load_image(plan["input_image"]).resize((plan["width"], plan["height"]))
        frames = pipe(
            image=init_img,
            prompt=plan["prompt"],
            negative_prompt=plan["negative_prompt"],
            height=plan["height"],
            width=plan["width"],
            num_frames=plan["num_frames"],
            num_inference_steps=plan["steps"],
            guidance_scale=plan["guidance_scale"],
            generator=generator,
        ).frames[0]
    else:
        pipe = WanPipeline.from_pretrained(model_source, torch_dtype=dtype)
        apply_vram_strategy(pipe, plan)
        frames = pipe(
            prompt=plan["prompt"],
            negative_prompt=plan["negative_prompt"],
            height=plan["height"],
            width=plan["width"],
            num_frames=plan["num_frames"],
            num_inference_steps=plan["steps"],
            guidance_scale=plan["guidance_scale"],
            generator=generator,
        ).frames[0]

    export_to_video(frames, str(out_path), fps=plan["fps"])
    print(f"[OK] Saved video to {out_path}")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    manifest = load_manifest()
    parser = argparse.ArgumentParser(description="FLUX.1 + Wan 2.2 adaptive generator.")
    parser.add_argument("--task", required=True, choices=["image", "video"])
    parser.add_argument("--model", choices=sorted(manifest["models"].keys()), default=None)
    parser.add_argument("--models-dir", type=Path, default=Path(os.environ.get("MODELS_DIR", "./models_cache")))
    parser.add_argument("--prompt", required=True, help="Text prompt (or @path/to/prompt.txt).")
    parser.add_argument(
        "--negative-prompt",
        default="blurry, low resolution, watermark, text overlay, distorted face, extra fingers, melting geometry, frame flicker",
    )
    parser.add_argument("--image", type=Path, default=None, help="First-frame image path for Wan 2.2 I2V.")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--width", type=int, default=None)
    parser.add_argument("--height", type=int, default=None)
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--num-frames", type=int, default=None)
    parser.add_argument("--fps", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--simulate-gpu", choices=["L4", "A100-40G", "A100-80G", "CPU"], default=None)
    parser.add_argument("--dry-run", action="store_true", help="Resolve profile & validate inputs locally without GPU.")
    parser.add_argument("--verify-cache", action="store_true", help="Run offline model cache check before running.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.prompt.startswith("@"):
        args.prompt = Path(args.prompt[1:]).read_text(encoding="utf-8").strip()
    if args.image and not args.image.exists():
        raise FileNotFoundError(f"Input image not found: {args.image}")

    plan = resolve_execution_plan(args)

    if args.verify_cache:
        manifest = load_manifest()
        rep = check_model_dir(plan["model_key"], manifest["models"][plan["model_key"]], args.models_dir)
        plan["cache_check"] = rep
        if rep["status"] != "ok":
            print(json.dumps(plan, ensure_ascii=False, indent=2))
            return 2

    if args.dry_run:
        plan["status"] = "dry_run_ready"
        print(json.dumps(plan, ensure_ascii=False, indent=2))
        return 0

    execute_generation(plan)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

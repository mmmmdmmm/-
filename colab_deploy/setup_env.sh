#!/usr/bin/env bash
# Zero-waste environment installer for FLUX.1 + Wan 2.2 on Google Colab (L4 / A100) or Linux GPU hosts.
# Usage:
#   bash colab_deploy/setup_env.sh --dry-run   # Print exact install plan without modifying system
#   bash colab_deploy/setup_env.sh             # Install pinned ML dependencies on active GPU host

set -euo pipefail

DRY_RUN=0
if [[ "${1:-}" == "--dry-run" ]]; then
  DRY_RUN=1
fi

PKGS=(
  "diffusers>=0.35.0"
  "transformers>=4.49.0"
  "accelerate>=1.2.0"
  "safetensors>=0.4.5"
  "huggingface_hub[hf_transfer]>=0.28.0"
  "sentencepiece"
  "protobuf"
  "ftfy"
  "imageio[ffmpeg]"
  "pillow"
  "torchao"
)

echo "=== FLUX.1 + Wan 2.2 Runtime Environment Setup ==="
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
else
  echo "[INFO] No NVIDIA GPU detected in current host (CPU-only environment)."
fi

echo "[INFO] Packages to install:"
printf '  - %s\n' "${PKGS[@]}"

if [[ "$DRY_RUN" -eq 1 ]]; then
  echo "[DRY-RUN] Skipping pip install. Environment unchanged."
  exit 0
fi

export HF_HUB_ENABLE_HF_TRANSFER=1
python3 -m pip install -U --quiet "${PKGS[@]}"
echo "[OK] Dependencies installed successfully."

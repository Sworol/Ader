#!/usr/bin/env bash
set -euo pipefail

# Prefetch Hugging Face assets required by this repo's autopipe presets.
# Intended to avoid flaky online HEAD/redirect behavior during training.
#
# Usage:
#   conda activate ader
#   bash scripts/prefetch_hf_pretrained.sh
#
# Optional env:
#   HF_ENDPOINT=https://hf-mirror.com
#   HF_HOME=/path/to/big_disk/.hf
#   HUGGINGFACE_HUB_CACHE=/path/to/big_disk/.hf/hub

echo "[prefetch] python: $(command -v python || true)"
echo "[prefetch] huggingface-cli: $(command -v huggingface-cli || true)"

export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
echo "[prefetch] HF_ENDPOINT=$HF_ENDPOINT"

if [[ -n "${HF_HOME:-}" ]]; then
  echo "[prefetch] HF_HOME=$HF_HOME"
fi
if [[ -n "${HUGGINGFACE_HUB_CACHE:-}" ]]; then
  echo "[prefetch] HUGGINGFACE_HUB_CACHE=$HUGGINGFACE_HUB_CACHE"
fi

# Ensure tool exists in the current environment.
python -m pip -q show huggingface_hub >/dev/null 2>&1 || {
  echo "[prefetch] installing huggingface_hub..."
  python -m pip install -U huggingface_hub
}

if ! command -v huggingface-cli >/dev/null 2>&1; then
  echo "[prefetch] ERROR: huggingface-cli not found after installing huggingface_hub" >&2
  exit 2
fi

# timm model ids observed in logs:
# - destseg: timm/resnet18.a1_in1k
# - mambaad: timm/resnet34.a1_in1k
MODELS=(
  "timm/resnet18.a1_in1k"
  "timm/resnet34.a1_in1k"
)

for m in "${MODELS[@]}"; do
  echo "[prefetch] downloading model: $m"
  huggingface-cli download --resume-download "$m" >/dev/null
  echo "[prefetch] ok: $m"
done

echo "[prefetch] done"


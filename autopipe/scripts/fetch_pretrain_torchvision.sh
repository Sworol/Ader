#!/usr/bin/env bash
set -euo pipefail

# Fetch common torchvision pretrained backbones into model/pretrain/
# This avoids timm/HF hub downloads (which may fail behind mirrors).
#
# Usage:
#   conda activate ader
#   cd /home/ufile/group_3/zjx/Ader
#   bash scripts/fetch_pretrain_torchvision.sh

cd "$(dirname "$0")/.."

out_dir="model/pretrain"
mkdir -p "$out_dir"

fetch() {
  local url="$1"
  local out="$2"
  if [[ -s "$out" ]]; then
    echo "[pretrain] exists: $out"
    return 0
  fi
  echo "[pretrain] downloading: $url -> $out"
  curl -fL --retry 5 --retry-delay 2 --connect-timeout 10 "$url" -o "$out"
}

fetch "https://download.pytorch.org/models/resnet18-f37072fd.pth" "$out_dir/resnet18-f37072fd.pth"
fetch "https://download.pytorch.org/models/resnet34-b627a593.pth" "$out_dir/resnet34-b627a593.pth"
fetch "https://download.pytorch.org/models/resnet50-0676ba61.pth" "$out_dir/resnet50-0676ba61.pth"

echo "[pretrain] done"

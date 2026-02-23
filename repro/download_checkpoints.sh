#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

if command -v wget >/dev/null 2>&1; then
  DL=(wget -c -O)
elif command -v curl >/dev/null 2>&1; then
  DL=(curl -L -o)
else
  echo "Please install wget or curl first." >&2
  exit 1
fi

download() {
  local url="$1"
  local out="$2"
  if [[ -f "$out" ]]; then
    echo "[skip] $out already exists"
    return
  fi
  mkdir -p "$(dirname "$out")"
  echo "[down] $url"
  "${DL[@]}" "$out" "$url"
}

download "https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_large.pt" \
  "$ROOT_DIR/tools/sam2/checkpoints/sam2.1_hiera_large.pt"

download "https://huggingface.co/facebook/cotracker3/resolve/main/baseline_offline.pth" \
  "$ROOT_DIR/co-tracker/checkpoints/baseline_offline.pth"

echo "All checkpoints are ready."

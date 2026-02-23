#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

python -m pip install -e "$ROOT_DIR/tools/sam2"
python -m pip install -e "$ROOT_DIR/co-tracker"

echo "Local packages installed."

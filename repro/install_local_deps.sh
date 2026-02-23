#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

if ! command -v uv >/dev/null 2>&1; then
  echo "uv is not installed. Please install uv first: https://docs.astral.sh/uv/getting-started/installation/"
  exit 1
fi

uv sync --project "$ROOT_DIR" "$@"

echo "uv dependencies synced (including editable local packages)."

#!/usr/bin/env python3
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

required_files = [
    ROOT / "add_vertices_horsejump.py",
    ROOT / "horsejump.py",
    ROOT / "util.py",
    ROOT / "tools" / "sam2" / "sam2" / "build_sam.py",
    ROOT / "co-tracker" / "cotracker" / "predictor.py",
]

optional_checkpoints = [
    ROOT / "tools" / "sam2" / "checkpoints" / "sam2.1_hiera_large.pt",
    ROOT / "co-tracker" / "checkpoints" / "baseline_offline.pth",
]

errors = []
warnings = []

for f in required_files:
    if not f.exists():
        errors.append(f"missing required file: {f.relative_to(ROOT)}")

for c in optional_checkpoints:
    if not c.exists():
        warnings.append(f"missing checkpoint: {c.relative_to(ROOT)}")

print("=== Horsejump Pipeline Check ===")
if errors:
    print("[FAIL]")
    for e in errors:
        print(" -", e)
else:
    print("[PASS] required files are complete")

if warnings:
    print("\n[WARN] checkpoints not ready yet:")
    for w in warnings:
        print(" -", w)
    print("Run: bash repro/download_checkpoints.sh")

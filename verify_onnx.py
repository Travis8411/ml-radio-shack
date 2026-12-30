# Copyright (C) 2026 Travis Rodriguez
# SPDX-License-Identifier: GPL-3.0-or-later
import glob
import os
import onnxruntime as ort

for tier_dir in ("exports/light", "exports/heavy"):
    print(f"\n=== Checking {tier_dir} ===")
    files = sorted(glob.glob(os.path.join(tier_dir, "*.onnx")))
    if not files:
        print("  (no .onnx files found)")
        continue
    ok = fail = 0
    for path in files:
        try:
            sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
            ins = [(i.name, i.shape) for i in sess.get_inputs()]
            print(f"  [OK]   {os.path.basename(path):32s} inputs={ins}")
            ok += 1
        except Exception as e:
            print(f"  [FAIL] {os.path.basename(path):32s} -> {e}")
            fail += 1
    print(f"  Summary: {ok} OK, {fail} failed")

"""
clean_onnx.py  —  Fix 'output0 occurs in value_info but also in model IO'
=========================================================================
Ultralytics ONNX exports sometimes duplicate output tensors in value_info,
which AI Hub's quantizer rejects. This removes value_info entries that
collide with the model's declared inputs/outputs.

Run:  python clean_onnx.py
Out:  best1_clean.onnx   (use this for AI Hub conversion)
"""

import onnx

SRC = "best1.onnx"
DST = "best1_clean.onnx"

m = onnx.load(SRC)
g = m.graph

# names that are real model inputs/outputs
io_names = {t.name for t in g.input} | {t.name for t in g.output}

# remove any value_info entry whose name is also a model input/output
keep = [vi for vi in g.value_info if vi.name not in io_names]
removed = len(g.value_info) - len(keep)

del g.value_info[:]
g.value_info.extend(keep)

onnx.checker.check_model(m)
onnx.save(m, DST)
print(f"[CLEAN] removed {removed} colliding value_info entries")
print(f"[CLEAN] saved {DST}")
print(f"[CLEAN] inputs : {[t.name for t in g.input]}")
print(f"[CLEAN] outputs: {[t.name for t in g.output]}")
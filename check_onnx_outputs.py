"""
check_onnx_outputs.py  —  verify the ORIGINAL onnx has working scores
=====================================================================
Run on LAPTOP. Checks if best1.onnx (the CPU model, BEFORE QNN conversion)
has real scores. If the CPU onnx has scores but the QNN doesn't, the
conversion broke them. If even the CPU onnx has zero scores, the export
from best1.pt is the problem.
"""
import onnxruntime as ort
import numpy as np

M = "best1.onnx"
sess = ort.InferenceSession(M, providers=["CPUExecutionProvider"])
inp = sess.get_inputs()[0]
print("input:", inp.name, inp.shape, inp.type)
print("outputs:")
for o in sess.get_outputs():
    print("  ", o.name, o.shape, o.type)

# random input just to see output ranges/structure
dummy = np.random.rand(1,3,640,640).astype(np.float32)
outs = sess.run(None, {inp.name: dummy})
print(f"\n{len(outs)} output tensors:")
for i,o in enumerate(outs):
    a = np.squeeze(o)
    print(f"out[{i}] shape={o.shape}")
    if a.ndim==2:
        if a.shape[0] < a.shape[1]: a = a.T
        print(f"   reshaped {a.shape}, cols:")
        for c in range(min(a.shape[1], 10)):
            print(f"     col[{c}] min={float(a[:,c].min()):.3f} max={float(a[:,c].max()):.3f}")
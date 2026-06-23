"""
export_raw.py  —  export YOLO26 WITHOUT the NMS head for QNN
=============================================================
YOLO26's default ONNX bakes in NMS (model.23) with float ops the NPU
rejects. This tries several ways to get a raw, NPU-friendly export.
Run on laptop: python export_raw.py
"""
from ultralytics import YOLO

m = YOLO("phase1.pt")
print("classes:", m.names)

# Attempt 1: explicit nms=False + no simplify quirks
print("\n--- attempt: nms=False, opset 13 ---")
try:
    path = m.export(format="onnx", opset=13, simplify=False,
                    imgsz=640, nms=False, dynamic=False)
    print("exported:", path)
except Exception as e:
    print("failed:", e)

# Inspect the result
import onnxruntime as ort
import numpy as np
s = ort.InferenceSession("phase1.onnx", providers=["CPUExecutionProvider"])
print("\noutputs:")
for o in s.get_outputs():
    print("  ", o.name, o.shape, o.type)
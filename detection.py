"""
detection.py  —  YOLO26 drone detector (NPU/CPU), (1,300,6) NMS-baked output
============================================================================
YOLO26 exports with NMS embedded. Output = (1, 300, 6):
  each row = [x1, y1, x2, y2, score, class]  in letterboxed 640-space.
NMS already done -> just filter by score + un-letterbox. Simpler & fast.

run(frame) -> [(x1,y1,x2,y2,score,cls_id), ...] in original frame coords.
"""

import os

import cv2
import numpy as np
import onnxruntime as ort

from config import USE_NPU, YOLO_QNN_MODEL, QNN_BACKEND_LIB

CONFIDENCE = 0.25
INPUT_SIZE = 640
MODEL_ONNX = "phase1.onnx"
CLASSES    = ["UAV_DRONE"]          # model has 1 class
CLASS_IDS  = set(range(len(CLASSES)))


class Detector:
    def __init__(self, conf=CONFIDENCE, input_size=INPUT_SIZE,
                 backend_path=None, model_path=None):
        self.conf       = conf
        self.input_size = input_size
        self.on_npu     = False
        self._backend   = backend_path or QNN_BACKEND_LIB

        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        self.session = self._build_session(opts, model_path)
        inp = self.session.get_inputs()[0]
        self.input_name = inp.name
        self.in_dtype   = np.uint8 if "uint8" in inp.type else np.float32
        ishape = inp.shape
        self.is_nhwc = (len(ishape) == 4 and ishape[-1] == 3)
        print(f"[DET] input={ishape} dtype={self.in_dtype.__name__} "
              f"nhwc={self.is_nhwc} npu={self.on_npu}")
        print(f"[DET] Classes: {CLASSES}")

    def _build_session(self, opts, model_path):
        if USE_NPU:
            qnn_model = model_path or YOLO_QNN_MODEL
            if os.path.exists(qnn_model):
                try:
                    sess = ort.InferenceSession(
                        qnn_model, sess_options=opts,
                        providers=["QNNExecutionProvider", "CPUExecutionProvider"],
                        provider_options=[{"backend_path": self._backend}, {}])
                    if "QNNExecutionProvider" in sess.get_providers():
                        self.on_npu = True
                        print(f"[DET] YOLO on NPU (QNN): {qnn_model}")
                        return sess
                except Exception:
                    import traceback
                    print("[DET] QNN FAILED:")
                    traceback.print_exc()
            else:
                print(f"[DET] {qnn_model} not found — CPU fallback")

        opts.intra_op_num_threads = 4
        opts.inter_op_num_threads = 1
        sess = ort.InferenceSession(
            MODEL_ONNX, sess_options=opts,
            providers=["CPUExecutionProvider"])
        print(f"[DET] YOLO on CPU: {MODEL_ONNX}")
        return sess

    # ── letterbox ────────────────────────────────────────────────────────────────
    def _letterbox(self, frame):
        fh, fw = frame.shape[:2]
        s = min(self.input_size / fw, self.input_size / fh)
        nw, nh = int(fw * s), int(fh * s)
        px, py = (self.input_size - nw) // 2, (self.input_size - nh) // 2
        resized = cv2.resize(frame, (nw, nh))
        canvas = np.full((self.input_size, self.input_size, 3), 114, np.uint8)
        canvas[py:py+nh, px:px+nw] = resized
        return canvas, s, px, py

    def _to_tensor(self, canvas_bgr):
        img = cv2.cvtColor(canvas_bgr, cv2.COLOR_BGR2RGB)
        t = img.astype(np.uint8) if self.in_dtype == np.uint8 else img.astype(np.float32) / 255.0
        if self.is_nhwc:
            return np.expand_dims(t, 0)
        return np.expand_dims(np.transpose(t, (2, 0, 1)), 0)

    # ── inference + parse (1,300,6) + un-letterbox ──────────────────────────────
    def run(self, frame):
        fh, fw = frame.shape[:2]
        canvas, s, px, py = self._letterbox(frame)
        tensor = self._to_tensor(canvas)

        out = self.session.run(None, {self.input_name: tensor})[0]
        out = np.squeeze(out)                 # (300, 6)
        if out.ndim != 2 or out.shape[1] != 6:
            # safety: if shape unexpected, bail
            return []

        scores = out[:, 4]
        keep = scores >= self.conf
        if not np.any(keep):
            return []

        rows = out[keep]
        dets = []
        for r in rows:
            x1, y1, x2, y2, sc, cls = r
            cls = int(cls)
            if cls not in CLASS_IDS:
                continue
            # un-letterbox: remove pad, divide by scale
            ox1 = (x1 - px) / s
            oy1 = (y1 - py) / s
            ox2 = (x2 - px) / s
            oy2 = (y2 - py) / s
            ox1 = max(0, min(fw, ox1)); ox2 = max(0, min(fw, ox2))
            oy1 = max(0, min(fh, oy1)); oy2 = max(0, min(fh, oy2))
            if ox2 - ox1 < 2 or oy2 - oy1 < 2:
                continue
            dets.append((int(ox1), int(oy1), int(ox2), int(oy2),
                         float(sc), cls))
        return dets
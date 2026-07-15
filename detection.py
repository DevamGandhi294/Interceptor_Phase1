"""
detection.py  —  YOLOv8n drone detector
========================================
NPU path  : QNN context binary (.bin) via onnxruntime QNNExecutionProvider
CPU path  : ONNX via onnxruntime CPUExecutionProvider (fallback)

Your team fills in:
  QNN_MODEL  path in config.py
  QNN_BACKEND_LIB path in config.py

run(frame) -> [(x1,y1,x2,y2,score,cls_id), ...]
"""

import os
import cv2
import numpy as np

from config import (
    USE_NPU,
    QNN_MODEL, QNN_BACKEND_LIB,
    YOLO_CPU_MODEL,
    DET_CONF, DET_NMS_IOU, DET_INPUT_SIZE,
)

CLASSES   = ["drone"]
CLASS_IDS = set(range(len(CLASSES)))


class Detector:
    def __init__(self, conf=DET_CONF, input_size=DET_INPUT_SIZE,
                 model_path=None):
        self.conf       = conf
        self.input_size = input_size
        self.on_npu     = False
        self._session   = None
        self.input_name = None
        self.in_dtype   = np.float32
        self.is_nhwc    = False

        if USE_NPU:
            self._init_npu(model_path or QNN_MODEL)

        if not self.on_npu:
            self._init_cpu()

        print(f"[DET] npu={self.on_npu}  conf={self.conf}  "
              f"input={self.input_size}  classes={CLASSES}")

    # ── NPU init (QNN) ────────────────────────────────────────────────────────
    def _init_npu(self, model_path):
        """
        Load model via onnxruntime QNNExecutionProvider.
        Your team's .bin file goes here.
        model_path = path to phase1_qnn.bin or quantized ONNX
        """
        if not os.path.exists(model_path):
            print(f"[DET] NPU model not found: {model_path} — CPU fallback")
            return

        try:
            import onnxruntime as ort

            opts = ort.SessionOptions()
            opts.graph_optimization_level = \
                ort.GraphOptimizationLevel.ORT_ENABLE_ALL

            # QNN Execution Provider — targets Hexagon DSP (NPU)
            providers = ["QNNExecutionProvider", "CPUExecutionProvider"]
            provider_options = [
                {
                    "backend_path":          QNN_BACKEND_LIB,
                    "enable_htp_fp16_precision": "1",
                    # if your team's bin is a pre-compiled context binary:
                    # "qnn_context_cache_enable": "1",
                    # "qnn_context_cache_path":   model_path,
                },
                {}
            ]

            sess = ort.InferenceSession(
                model_path,
                sess_options=opts,
                providers=providers,
                provider_options=provider_options,
            )

            active = sess.get_providers()[0]
            if "QNN" not in active:
                print(f"[DET] QNN not active (got {active}) — CPU fallback")
                return

            self._session   = sess
            self.input_name = sess.get_inputs()[0].name
            inp             = sess.get_inputs()[0]
            self.in_dtype   = (np.uint8
                               if "uint8" in inp.type
                               else np.float32)
            ishape          = inp.shape
            self.is_nhwc    = (len(ishape) == 4 and ishape[-1] == 3)
            self.on_npu     = True

            print(f"[DET] YOLO on NPU (QNN HTP)")
            print(f"[DET] input={ishape}  dtype={self.in_dtype.__name__}"
                  f"  nhwc={self.is_nhwc}")

        except Exception:
            import traceback
            print("[DET] NPU init FAILED:")
            traceback.print_exc()
            self._session = None

    # ── CPU init (ONNX fallback) ──────────────────────────────────────────────
    def _init_cpu(self):
        try:
            import onnxruntime as ort

            opts = ort.SessionOptions()
            opts.graph_optimization_level = \
                ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            opts.intra_op_num_threads = 4
            opts.inter_op_num_threads = 1

            sess = ort.InferenceSession(
                YOLO_CPU_MODEL,
                sess_options=opts,
                providers=["CPUExecutionProvider"],
            )
            self._session   = sess
            self.input_name = sess.get_inputs()[0].name
            inp             = sess.get_inputs()[0]
            self.in_dtype   = np.float32
            ishape          = inp.shape
            self.is_nhwc    = (len(ishape) == 4 and ishape[-1] == 3)
            print(f"[DET] YOLO on CPU: {YOLO_CPU_MODEL}")

        except Exception:
            import traceback
            print("[DET] CPU init FAILED:")
            traceback.print_exc()

    # ── letterbox ─────────────────────────────────────────────────────────────
    def _letterbox(self, frame):
        fh, fw = frame.shape[:2]
        s  = min(self.input_size / fw, self.input_size / fh)
        nw, nh = int(fw * s), int(fh * s)
        px, py = (self.input_size - nw) // 2, (self.input_size - nh) // 2
        resized = cv2.resize(frame, (nw, nh))
        canvas  = np.full(
            (self.input_size, self.input_size, 3), 114, np.uint8)
        canvas[py:py+nh, px:px+nw] = resized
        return canvas, s, px, py

    # ── preprocess ────────────────────────────────────────────────────────────
    def _to_tensor(self, canvas_bgr):
        img = cv2.cvtColor(canvas_bgr, cv2.COLOR_BGR2RGB)
        if self.in_dtype == np.uint8:
            t = img.astype(np.uint8)
        else:
            t = img.astype(np.float32) / 255.0
        if self.is_nhwc:
            return np.expand_dims(t, 0)                        # NHWC
        return np.expand_dims(np.transpose(t, (2, 0, 1)), 0)  # NCHW

    # ── inference ─────────────────────────────────────────────────────────────
    def _infer(self, canvas_bgr):
        if self._session is None:
            return None
        tensor = self._to_tensor(canvas_bgr)
        return self._session.run(None, {self.input_name: tensor})[0]

    # ── parse + NMS ───────────────────────────────────────────────────────────
    def _parse(self, out, s, px, py, fw, fh):
        out = np.squeeze(out)
        if out.ndim == 2 and out.shape[0] == 5:
            out = out.T                    # (5,8400) → (8400,5)

        scores = out[:, 4].astype(np.float32)
        keep   = scores >= self.conf
        if not np.any(keep):
            return []

        rows = out[keep]
        sc   = rows[:, 4]
        cx, cy = rows[:, 0], rows[:, 1]
        w,  h  = rows[:, 2], rows[:, 3]

        x1 = (cx - w/2 - px) / s;  x2 = (cx + w/2 - px) / s
        y1 = (cy - h/2 - py) / s;  y2 = (cy + h/2 - py) / s

        x1 = np.clip(x1, 0, fw);  x2 = np.clip(x2, 0, fw)
        y1 = np.clip(y1, 0, fh);  y2 = np.clip(y2, 0, fh)

        boxes = np.stack([x1, y1, x2-x1, y2-y1], axis=1).tolist()
        idxs  = cv2.dnn.NMSBoxes(
            boxes, sc.tolist(), self.conf, DET_NMS_IOU)
        if len(idxs) == 0:
            return []

        dets = []
        for i in np.array(idxs).flatten():
            if (x2[i]-x1[i]) < 2 or (y2[i]-y1[i]) < 2:
                continue
            dets.append((int(x1[i]), int(y1[i]),
                         int(x2[i]), int(y2[i]),
                         float(sc[i]), 0))
        return dets

    # ── public run ────────────────────────────────────────────────────────────
    def run(self, frame):
        if self._session is None:
            return []
        fh, fw          = frame.shape[:2]
        canvas, s, px, py = self._letterbox(frame)
        raw             = self._infer(canvas)
        if raw is None:
            return []
        return self._parse(raw, s, px, py, fw, fh)

    def release(self):
        self._session = None
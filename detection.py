"""
detection.py  —  YOLOv8n drone detector on Radxa Dragon Q6A NPU
=================================================================
Runtime: qai_appbuilder.QNNContext (QNN HTP).
Model: phase1_qnn.bin  (YOLOv8n, 1 class 'drone', 640x640 input)
Outputs:
    outputs[0] -> boxes   (4, 8400)   [cx, cy, w, h]  in 640x640 space
    outputs[1] -> scores  (8400,)

run(frame) -> [(x1, y1, x2, y2, score, cls_id), ...]

Behavior on NPU trouble:
  - Empty/short output no longer crashes (guarded) and no longer triggers
    a mid-run session rebuild. Rebuilding while libcamera holds the render
    node just fails repeatedly (0x80000406), so we DON'T do it. Instead we
    set self.npu_ok = False and return [] so the pipeline coasts. main.py
    warms the NPU up BEFORE the camera opens and checks self.npu_ok there;
    if the DSP is wedged, the fix is ./npu_recover.sh, not a rebuild loop.
  - close() releases the context so a clean exit doesn't wedge the cDSP.
"""

import cv2
import numpy as np
from qai_appbuilder import QNNContext

from config import (
    USE_NPU,
    YOLO_MODEL_NAME,
    YOLO_QNN_MODEL_BIN,
    QNN_BACKEND_LIB_PATH,
    QNN_SYSTEM_LIB_PATH,
    QNN_RUNTIME,
    YOLO_INPUT_SIZE,
    YOLO_NUM_ANCHORS,
)

CONFIDENCE = 0.25
NMS_IOU    = 0.45

CLASSES    = ["drone"]
CLASS_IDS  = set(range(len(CLASSES)))


class Detector:
    """
    NPU-only YOLOv8n detector via qai_appbuilder.

    Usage (unchanged):
        detector = Detector()
        dets = detector.run(frame)

    Extra:
        detector.npu_ok   -> True after a successful inference,
                             False after an empty/failed one.
                             main.py uses this during warm-up.
    """

    def __init__(self,
                 conf=CONFIDENCE,
                 input_size=YOLO_INPUT_SIZE,
                 num_anchors=YOLO_NUM_ANCHORS,
                 model_name=YOLO_MODEL_NAME,
                 model_path=YOLO_QNN_MODEL_BIN,
                 backend_lib_path=QNN_BACKEND_LIB_PATH,
                 system_lib_path=QNN_SYSTEM_LIB_PATH,
                 runtime=QNN_RUNTIME):

        if not USE_NPU:
            print("[DET] WARNING: USE_NPU is False in config.py, but this "
                  "Detector is NPU-only (qai_appbuilder). Proceeding anyway.")

        self.conf        = conf
        self.input_size  = input_size
        self.num_anchors = num_anchors
        self.on_npu      = True
        self.npu_ok      = False        # set True after first good inference

        self.ctx = QNNContext(
            model_name=model_name,
            model_path=model_path,
            backend_lib_path=backend_lib_path,
            system_lib_path=system_lib_path,
            runtime=runtime,
        )

        print(f"[DET] YOLO on NPU (QNN/qai_appbuilder): {model_path}")
        print(f"[DET] input={input_size}x{input_size}  anchors={num_anchors}  "
              f"conf={conf}")
        print(f"[DET] Classes: {CLASSES}")

    # ── clean release of the NPU (prevents wedged DSP on exit) ──────────────
    def close(self):
        if getattr(self, "ctx", None) is not None:
            try:
                del self.ctx
            except Exception:
                pass
            self.ctx = None

    def __del__(self):
        self.close()

    # ── letterbox: aspect-preserving resize + pad to square ─────────────────
    def _letterbox(self, frame):
        fh, fw = frame.shape[:2]
        s = min(self.input_size / fw, self.input_size / fh)
        nw, nh = int(fw * s), int(fh * s)
        px, py = (self.input_size - nw) // 2, (self.input_size - nh) // 2
        resized = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_LINEAR)
        canvas = np.full((self.input_size, self.input_size, 3), 114, np.uint8)
        canvas[py:py + nh, px:px + nw] = resized
        return canvas, s, px, py

    # ── BGR canvas -> NCHW float32 [0,1] tensor ─────────────────────────────
    def _to_tensor(self, canvas_bgr):
        rgb = cv2.cvtColor(canvas_bgr, cv2.COLOR_BGR2RGB)
        inp = rgb.astype(np.float32)
        inp /= 255.0
        inp = np.transpose(inp, (2, 0, 1))
        inp = np.expand_dims(inp, axis=0)
        return np.ascontiguousarray(inp)

    # ── inference + vectorized decode + NMS + un-letterbox ──────────────────
    def run(self, frame):
        fh, fw = frame.shape[:2]
        canvas, s, px, py = self._letterbox(frame)
        tensor = self._to_tensor(canvas)

        outputs = self.ctx.Inference(tensor) if self.ctx is not None else None

        # ── guard: empty/short output = NPU device not created / wedged ─────
        # Do NOT rebuild here — a rebuild while libcamera holds the render
        # node fails repeatedly (0x80000406). Just flag it and coast.
        if not outputs or len(outputs) < 2:
            self.npu_ok = False
            return []

        self.npu_ok = True

        boxes  = np.asarray(outputs[0], dtype=np.float32).reshape(4, self.num_anchors)
        scores = np.asarray(outputs[1], dtype=np.float32).reshape(self.num_anchors)

        keep = scores >= self.conf
        if not np.any(keep):
            return []

        cx, cy, w, h = boxes[0, keep], boxes[1, keep], boxes[2, keep], boxes[3, keep]
        sc = scores[keep]

        x1 = cx - w / 2.0
        y1 = cy - h / 2.0
        x2 = cx + w / 2.0
        y2 = cy + h / 2.0

        # un-letterbox -> original frame coords
        x1 = (x1 - px) / s
        x2 = (x2 - px) / s
        y1 = (y1 - py) / s
        y2 = (y2 - py) / s

        x1 = np.clip(x1, 0, fw)
        x2 = np.clip(x2, 0, fw)
        y1 = np.clip(y1, 0, fh)
        y2 = np.clip(y2, 0, fh)

        boxes_xywh = np.stack([x1, y1, x2 - x1, y2 - y1], axis=1).tolist()
        idxs = cv2.dnn.NMSBoxes(boxes_xywh, sc.tolist(), self.conf, NMS_IOU)
        if len(idxs) == 0:
            return []

        dets = []
        for i in np.array(idxs).flatten():
            if (x2[i] - x1[i]) < 2 or (y2[i] - y1[i]) < 2:
                continue
            dets.append((
                int(x1[i]), int(y1[i]), int(x2[i]), int(y2[i]),
                float(sc[i]), 0,
            ))
        return dets

"""Re-ID vector store with a simple adaptive threshold."""

from collections import deque

import numpy as np

from config import (
    ADAPTIVE_THR_FACTOR,
    BBOX_STABLE_RATIO,
    MIN_BBOX_SIZE,
    MIN_TEMPLATES_ADAPTIVE,
    TEMPLATE_BANK_SIZE,
    TEMPLATE_SIMILARITY_THR,
)
from tracking.reid import ReIDEncoder


class TemplateBank:
    def __init__(self, encoder: ReIDEncoder):
        self._enc = encoder
        self._vectors = deque(maxlen=TEMPLATE_BANK_SIZE)
        self._count = 0
        self.threshold = TEMPLATE_SIMILARITY_THR
        self.last_score = None
        self.last_status = "NO TEMPLATES"

    def try_save(self, frame, box_xyxy, prev_box=None):
        x1, y1, x2, y2 = (int(v) for v in box_xyxy)
        w, h = x2 - x1, y2 - y1
        fh, fw = frame.shape[:2]
        if w < MIN_BBOX_SIZE or h < MIN_BBOX_SIZE:
            return False
        if x1 < 2 or y1 < 2 or x2 > fw - 2 or y2 > fh - 2:
            return False
        if prev_box is not None:
            px1, py1, px2, py2 = (int(v) for v in prev_box)
            prev_area = max(1, (px2 - px1) * (py2 - py1))
            curr_area = w * h
            ratio = abs(curr_area - prev_area) / prev_area
            if ratio > BBOX_STABLE_RATIO:
                return False
        vec = self._enc.encode(frame, box_xyxy)
        if vec is None:
            return False
        self._vectors.append(vec)
        self._count += 1
        self._update_adaptive_threshold()
        print(f"[BANK] saved  count={len(self._vectors)}  thr={self.threshold:.3f}")
        return True

    def save(self, frame, box_xyxy):
        vec = self._enc.encode(frame, box_xyxy)
        if vec is None:
            return
        self._vectors.append(vec)
        self._count += 1
        self._update_adaptive_threshold()

    def _update_adaptive_threshold(self):
        if len(self._vectors) < MIN_TEMPLATES_ADAPTIVE:
            self.threshold = TEMPLATE_SIMILARITY_THR
            return
        vecs = list(self._vectors)
        sims = []
        for i in range(len(vecs)):
            for j in range(i + 1, len(vecs)):
                sims.append(ReIDEncoder.similarity(vecs[i], vecs[j]))
        if sims:
            mean_sim = float(np.mean(sims))
            self.threshold = max(0.35, mean_sim * ADAPTIVE_THR_FACTOR)
            print(f"[BANK] adaptive thr={self.threshold:.3f}  mean_internal={mean_sim:.3f}")

    def verify(self, frame, box_xyxy):
        if len(self._vectors) == 0:
            self.last_status = "NO TEMPLATES"
            return True, 1.0
        vec = self._enc.encode(frame, box_xyxy)
        if vec is None:
            self.last_status = "BAD CROP"
            return True, 1.0
        scores = [ReIDEncoder.similarity(vec, v) for v in self._vectors]
        best = float(max(scores))
        avg = float(np.mean(scores))
        is_same = best >= self.threshold
        self.last_score = best
        self.last_status = f"{'SAME' if is_same else 'DIFF'}  {best:.3f}"
        print(f"[BANK] verify best={best:.3f} avg={avg:.3f}  thr={self.threshold:.3f}  → {'SAME' if is_same else 'DIFFERENT'}")
        return is_same, best

    def reset(self):
        self._vectors.clear()
        self._count = 0
        self.threshold = TEMPLATE_SIMILARITY_THR
        self.last_score = None
        self.last_status = "NO TEMPLATES"
        print("[BANK] reset")

    @property
    def has_templates(self):
        return len(self._vectors) > 0

    @property
    def template_count(self):
        return len(self._vectors)

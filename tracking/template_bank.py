"""
tracking/template_bank.py  —  Re-ID vector store + quality filter
==================================================================
Fix 1: quality filter before saving (stable bbox, inside frame, big enough)
Fix 3: adaptive threshold (auto-adjusts to your drone + lighting)
"""

import numpy as np
from collections import deque
from config import (
    TEMPLATE_BANK_SIZE,
    TEMPLATE_SIMILARITY_THR,
    ADAPTIVE_THR_FACTOR,
    MIN_TEMPLATES_ADAPTIVE,
    MIN_BBOX_SIZE,
    BBOX_STABLE_RATIO,
)
from tracking.reid import ReIDEncoder


class TemplateBank:
    def __init__(self, encoder: ReIDEncoder):
        self._enc       = encoder
        self._vectors   = deque(maxlen=TEMPLATE_BANK_SIZE)
        self._count     = 0
        self.threshold  = TEMPLATE_SIMILARITY_THR   # starts fixed, goes adaptive
        self.last_score  = None
        self.last_status = "NO TEMPLATES"

    # ── Fix 1: quality-filtered save ─────────────────────────────────────────
    def try_save(self, frame, box_xyxy, prev_box=None):
        """
        Save template only if crop quality passes all checks.
        prev_box: previous frame box — used for stability check.
        Returns True if saved, False if skipped.
        """
        x1, y1, x2, y2 = (int(v) for v in box_xyxy)
        w, h = x2-x1, y2-y1
        fh, fw = frame.shape[:2]

        # check 1: bbox big enough
        if w < MIN_BBOX_SIZE or h < MIN_BBOX_SIZE:
            return False

        # check 2: fully inside frame (not clipped)
        if x1 < 2 or y1 < 2 or x2 > fw-2 or y2 > fh-2:
            return False

        # check 3: bbox size stable (not blurry from fast move)
        if prev_box is not None:
            px1, py1, px2, py2 = (int(v) for v in prev_box)
            prev_area = max(1, (px2-px1)*(py2-py1))
            curr_area = w * h
            ratio = abs(curr_area - prev_area) / prev_area
            if ratio > BBOX_STABLE_RATIO:
                return False

        vec = self._enc.encode(frame, box_xyxy)
        if vec is None:
            return False

        self._vectors.append(vec)
        self._count += 1

        # Fix 3: update adaptive threshold after each save
        self._update_adaptive_threshold()
        print(f"[BANK] saved  count={len(self._vectors)}"
              f"  thr={self.threshold:.3f}")
        return True

    # ── keep old save() for backward compat (no quality filter) ──────────────
    def save(self, frame, box_xyxy):
        vec = self._enc.encode(frame, box_xyxy)
        if vec is None:
            return
        self._vectors.append(vec)
        self._count += 1
        self._update_adaptive_threshold()

    # ── Fix 3: adaptive threshold ─────────────────────────────────────────────
    def _update_adaptive_threshold(self):
        """
        Compute mean pairwise similarity between stored vectors.
        Use that as basis for threshold — auto-adjusts to your drone + lighting.
        """
        if len(self._vectors) < MIN_TEMPLATES_ADAPTIVE:
            self.threshold = TEMPLATE_SIMILARITY_THR
            return
        vecs = list(self._vectors)
        sims = []
        for i in range(len(vecs)):
            for j in range(i+1, len(vecs)):
                sims.append(ReIDEncoder.similarity(vecs[i], vecs[j]))
        if sims:
            mean_sim = float(np.mean(sims))
            self.threshold = max(0.35, mean_sim * ADAPTIVE_THR_FACTOR)
            print(f"[BANK] adaptive thr={self.threshold:.3f}"
                  f"  mean_internal={mean_sim:.3f}")

    # ── verify ────────────────────────────────────────────────────────────────
    def verify(self, frame, box_xyxy):
        """
        Returns (is_same: bool, best_score: float)
        Uses adaptive threshold if enough templates, fixed otherwise.
        """
        if len(self._vectors) == 0:
            self.last_status = "NO TEMPLATES"
            return True, 1.0

        vec = self._enc.encode(frame, box_xyxy)
        if vec is None:
            self.last_status = "BAD CROP"
            return True, 1.0

        scores  = [ReIDEncoder.similarity(vec, v) for v in self._vectors]
        best    = float(max(scores))
        avg     = float(np.mean(scores))
        is_same = best >= self.threshold

        self.last_score  = best
        self.last_status = f"{'SAME' if is_same else 'DIFF'}  {best:.3f}"
        print(f"[BANK] verify best={best:.3f} avg={avg:.3f}"
              f"  thr={self.threshold:.3f}"
              f"  → {'SAME' if is_same else 'DIFFERENT'}")
        return is_same, best

    # ── reset ─────────────────────────────────────────────────────────────────
    def reset(self):
        self._vectors.clear()
        self._count      = 0
        self.threshold   = TEMPLATE_SIMILARITY_THR
        self.last_score  = None
        self.last_status = "NO TEMPLATES"
        print("[BANK] reset")

    # ── status ────────────────────────────────────────────────────────────────
    @property
    def has_templates(self):
        return len(self._vectors) > 0

    @property
    def template_count(self):
        return len(self._vectors)

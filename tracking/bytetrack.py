"""
tracking/bytetrack.py  —  Single-target ByteTrack + Kalman
==========================================================
Detection-based tracking (uses YOLO detections every frame).
Two-tier association (high + low confidence) so small/faint drones
that score low are still tracked — the ByteTrack small-object trick.

Drop-in for the KalmanTracker role in main.py. Exposes the SAME
interface main.py already calls, so main.py barely changes:
    t = ByteTrackSingle()
    t.init(box)                 # lock onto a YOLO detection
    pred = t.predict()          # (x1,y1,x2,y2) or None
    t.update_with_detections(detections)  # call every frame while locked
    t.mark_lost(); t.is_lost
    t.reacquiring; t.enter_reacquire(); t.reacquire_expired
    t.reacquire_remaining; t.try_reacquire(dets)
    t.initialized; t.MAX_LOST; t.REMATCH_DIST
    t.reset()

Kalman role (your spec): Kalman smooths while tracking AND coasts when
the target is confidently lost.
"""

import time

import numpy as np

from config import (
    REACQUIRE_SECONDS,
    BYTETRACK_HIGH_THR,
    BYTETRACK_LOW_THR,
    BYTETRACK_MATCH_DIST,
)
from tracking.kalman import KalmanTracker, iou, center_dist


class ByteTrackSingle:
    MAX_LOST     = 20
    REMATCH_DIST = BYTETRACK_MATCH_DIST

    def __init__(self):
        self.kf = KalmanTracker()
        self.initialized = False
        self.lost_frames = 0
        self.reacquiring = False
        self.reacquire_deadline = None
        self.last_box  = None
        self.last_size = None

    # ── lifecycle (mirrors KalmanTracker) ──────────────────────────────────────
    def init(self, box):
        self.kf.init(box[:4])
        self.initialized = True
        self.lost_frames = 0
        self.reacquiring = False
        self.reacquire_deadline = None
        self.last_box  = box[:4]
        self.last_size = (box[2] - box[0], box[3] - box[1])

    def predict(self):
        if not self.initialized:
            return None
        return self.kf.predict()

    def reset(self):
        self.initialized = False
        self.lost_frames = 0
        self.reacquiring = False
        self.reacquire_deadline = None
        self.kf.reset()

    def mark_lost(self):
        self.lost_frames += 1

    @property
    def is_lost(self):
        return self.lost_frames > self.MAX_LOST

    # ── two-tier association (the ByteTrack core) ───────────────────────────────
    def update_with_detections(self, detections):
        """
        Call every frame while locked. Returns the matched box (xyxy,conf,cls)
        or None if no match this frame (caller then coasts on predict()).
        Two-tier: try high-confidence dets first, then low-confidence.
        """
        if not self.initialized:
            return None

        pred = self.kf.predict()              # where target should be now
        if pred is None:
            return None

        high = [d for d in detections if d[4] >= BYTETRACK_HIGH_THR]
        low  = [d for d in detections
                if BYTETRACK_LOW_THR <= d[4] < BYTETRACK_HIGH_THR]

        # 1) match against high-confidence detections
        match = self._best(pred, high)
        # 2) if none, match against low-confidence (small/faint targets)
        if match is None:
            match = self._best(pred, low)

        if match is not None:
            self.kf.update(match[:4])
            self.lost_frames = 0
            self.reacquiring = False
            self.reacquire_deadline = None
            self.last_box  = match[:4]
            self.last_size = (match[2] - match[0], match[3] - match[1])
            return match

        # no match this frame
        self.mark_lost()
        return None

    def _best(self, pred, dets):
        """Closest detection to prediction by IoU + distance, within range."""
        if not dets:
            return None
        best, best_s = None, -1
        for d in dets:
            dist = center_dist(d, pred)
            if dist > self.REMATCH_DIST:
                continue
            s = iou(d, pred) + (1 - dist / self.REMATCH_DIST) * 0.3
            if s > best_s:
                best_s, best = s, d
        return best

    # ── re-acquire (mirrors KalmanTracker) ──────────────────────────────────────
    def enter_reacquire(self):
        self.reacquiring = True
        self.reacquire_deadline = time.time() + REACQUIRE_SECONDS
        print(f"[BT] Target lost — re-acquiring for {REACQUIRE_SECONDS}s")

    @property
    def reacquire_expired(self):
        return (self.reacquiring and self.reacquire_deadline is not None
                and time.time() > self.reacquire_deadline)

    @property
    def reacquire_remaining(self):
        if not self.reacquiring or self.reacquire_deadline is None:
            return 0.0
        return max(0.0, self.reacquire_deadline - time.time())

    def try_reacquire(self, detections):
        """After loss: best detection by size similarity + proximity."""
        if not self.last_size or not detections:
            return None
        lw, lh = self.last_size
        best, best_s = None, -1
        for det in detections:
            x1, y1, x2, y2, conf, _ = det
            dw, dh = x2 - x1, y2 - y1
            wr = min(lw, dw) / max(lw, dw) if max(lw, dw) > 0 else 0
            hr = min(lh, dh) / max(lh, dh) if max(lh, dh) > 0 else 0
            size_s = (wr + hr) / 2
            iou_s  = iou(det, self.last_box) if self.last_box else 0
            s = size_s * 0.6 + iou_s * 0.3 + conf * 0.1
            if s > best_s and size_s > 0.4:   # 0.4: looser for small targets
                best_s, best = s, det
        return best
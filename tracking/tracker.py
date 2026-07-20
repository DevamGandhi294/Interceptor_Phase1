"""
tracking/tracker.py  —  Tracking-by-detection (YOLO + sticky EMA + median + verify)
===================================================================================
NO motion prediction while tracking. Stickier smoothing:
  - median of last N detection boxes (rejects jumpy outliers)
  - then EMA blend (low alpha = sticky)
  - separate position/size handling
Adaptive: large genuine moves still followed (so it doesn't lag a real move).

States: SCANNING -> VERIFYING -> LOCKED -> COASTING -> (rescan)
Includes compatibility properties for gui.py (reacquiring, initialized, etc).

Public (main.py):  out = trk.update(detections);  trk.reset()
out = {'state','box','center','score'}
"""

import time
from collections import deque

from config import (
    SCAN_CONF, LOCKED_CONF, CONFIRM_FRAMES, CONFIRM_MAX_JUMP,
    EMA_POS_ALPHA, EMA_SIZE_ALPHA, MAX_COAST_FRAMES, MATCH_DIST,
    REACQUIRE_SECONDS, MEDIAN_WINDOW,
)


def _center(b):
    return ((b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0)


def _dist(b1, b2):
    c1, c2 = _center(b1), _center(b2)
    return ((c1[0] - c2[0]) ** 2 + (c1[1] - c2[1]) ** 2) ** 0.5


def _iou(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    ua = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def _median(vals):
    s = sorted(vals)
    n = len(s)
    return s[n // 2] if n % 2 else (s[n//2 - 1] + s[n//2]) / 2.0


class Tracker:
    SCANNING  = "SCANNING"
    VERIFYING = "VERIFYING"
    LOCKED    = "LOCKED"
    COASTING  = "COASTING"
    LOST      = "LOST"

    def __init__(self):
        self.state = self.SCANNING
        self.cand_box   = None
        self.cand_count = 0
        self.box        = None      # smoothed box (xyxy floats)
        self.score      = 0.0
        self.last_box   = None
        self.last_vel   = (0.0, 0.0)
        self.coast      = 0
        self.reacq_deadline = None
        self.hist = deque(maxlen=MEDIAN_WINDOW)   # recent raw detection boxes

    def reset(self):
        self.state = self.SCANNING
        self.cand_box = None; self.cand_count = 0
        self.box = None; self.score = 0.0
        self.last_box = None; self.last_vel = (0.0, 0.0)
        self.coast = 0; self.reacq_deadline = None
        self.hist.clear()

    def update(self, detections):
        if self.state in (self.SCANNING, self.LOST, self.VERIFYING):
            return self._scan_verify(detections)
        return self._track(detections)

    # ── scan + verify ─────────────────────────────────────────────────────────────
    def _scan_verify(self, detections):
        cands = [d for d in detections if d[4] >= SCAN_CONF]
        if not cands:
            self.cand_box = None; self.cand_count = 0
            self.state = self.SCANNING
            return self._out(None)

        best = max(cands, key=lambda d: d[4])
        if self.cand_box is None:
            self.cand_box = best[:4]; self.cand_count = 1
            self.state = self.VERIFYING
            return self._out(best[:4], best[4])

        if _dist(best, self.cand_box) <= CONFIRM_MAX_JUMP:
            self.cand_count += 1
            self.cand_box = best[:4]
            if self.cand_count >= CONFIRM_FRAMES:
                self._lock(best)
                return self._out(self.box, best[4])
            self.state = self.VERIFYING
            return self._out(best[:4], best[4])
        else:
            self.cand_box = best[:4]; self.cand_count = 1
            self.state = self.VERIFYING
            return self._out(best[:4], best[4])

    def _lock(self, det):
        self.box = list(det[:4])
        self.score = det[4]
        self.last_box = list(det[:4])
        self.last_vel = (0.0, 0.0)
        self.coast = 0
        self.cand_box = None; self.cand_count = 0
        self.hist.clear()
        self.hist.append(list(det[:4]))
        self.state = self.LOCKED

    # ── track (LOCKED / COASTING) ─────────────────────────────────────────────────
    def _track(self, detections):
        ref = self.box if self.box is not None else self.last_box
        cands = [d for d in detections if d[4] >= LOCKED_CONF]
        match = self._match(ref, cands)

        if match is not None:
            self._apply_smoothing(match)
            if self.last_box is not None:
                pc = _center(self.last_box); nc = _center(self.box)
                self.last_vel = (nc[0]-pc[0], nc[1]-pc[1])
            self.last_box = list(self.box)
            self.score = match[4]
            self.coast = 0
            self.state = self.LOCKED
            return self._out(self.box, self.score)

        # lost this frame -> coast
        self.coast += 1
        if self.coast == 1:
            self.reacq_deadline = time.time() + REACQUIRE_SECONDS
        if self.coast <= MAX_COAST_FRAMES:
            if self.last_box is not None:
                vx, vy = self.last_vel
                vx *= 0.3; vy *= 0.3       # damped hint, stopped drone won't fly off
                self.box = [self.box[0]+vx, self.box[1]+vy,
                            self.box[2]+vx, self.box[3]+vy]
            self.state = self.COASTING
            return self._out(self.box, 0.0)

        self.reset()
        return self._out(None)

    def _match(self, ref, cands):
        if ref is None or not cands:
            return None
        best, best_s = None, -1
        for d in cands:
            dist = _dist(d, ref)
            if dist > MATCH_DIST:
                continue
            s = _iou(d, ref) + (1 - dist / MATCH_DIST) * 0.3
            if s > best_s:
                best_s, best = s, d
        return best

    def _apply_smoothing(self, det):
        """median(last N raw) -> sticky EMA. No motion prediction."""
        self.hist.append([float(det[0]), float(det[1]), float(det[2]), float(det[3])])

        # median box over recent detections (rejects jumpy outliers)
        mx1 = _median([b[0] for b in self.hist])
        my1 = _median([b[1] for b in self.hist])
        mx2 = _median([b[2] for b in self.hist])
        my2 = _median([b[3] for b in self.hist])
        mcx, mcy = (mx1+mx2)/2.0, (my1+my2)/2.0
        mw, mh = mx2-mx1, my2-my1

        if self.box is None:
            self.box = [mx1, my1, mx2, my2]
            return

        cx, cy = _center(self.box)
        w = self.box[2]-self.box[0]; h = self.box[3]-self.box[1]

        # adaptive: big genuine move -> follow harder (don't lag a real move)
        jump = ((mcx-cx)**2 + (mcy-cy)**2) ** 0.5
        a_pos = EMA_POS_ALPHA
        if jump > 60:
            a_pos = min(0.85, EMA_POS_ALPHA + 0.4)

        ncx = cx + a_pos * (mcx - cx)
        ncy = cy + a_pos * (mcy - cy)
        nw  = w  + EMA_SIZE_ALPHA * (mw - w)
        nh  = h  + EMA_SIZE_ALPHA * (mh - h)
        self.box = [ncx-nw/2, ncy-nh/2, ncx+nw/2, ncy+nh/2]

    # ── output ─────────────────────────────────────────────────────────────────
    def _out(self, box, score=0.0):
        if box is None:
            return {"state": self.state, "box": None, "center": None, "score": 0.0}
        b = [int(box[0]), int(box[1]), int(box[2]), int(box[3])]
        return {"state": self.state, "box": tuple(b),
                "center": ((b[0]+b[2])//2, (b[1]+b[3])//2), "score": float(score)}

    # ── flags + gui.py compatibility ─────────────────────────────────────────────
    @property
    def is_locked(self):
        return self.state in (self.LOCKED, self.COASTING)

    @property
    def reacquiring(self):
        return self.state == self.COASTING

    @property
    def initialized(self):
        return self.state in (self.LOCKED, self.COASTING)

    @property
    def is_lost(self):
        return self.state in (self.SCANNING, self.LOST)

    @property
    def lost_frames(self):
        return self.coast

    @property
    def MAX_LOST(self):
        return MAX_COAST_FRAMES

    @property
    def reacquire_remaining(self):
        if self.reacq_deadline is None:
            return 0.0
        return max(0.0, self.reacq_deadline - time.time())

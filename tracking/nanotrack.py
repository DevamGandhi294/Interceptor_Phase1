"""
tracking/nanotrack.py  —  NanoTrack v2 (+ CSRT fallback) + EMA smoothing
=========================================================================
Gives a raw bbox every frame; EMA + median window smooth it.

AUTO-LOCK: main.py seeds this the instant a detection >= conf appears.
init() reaches LOCKED on success so the HUD turns green immediately.

ROBUST BACKEND SELECTION (the fix):
  Some OpenCV builds lack cv2.TrackerNano (it lives in opencv-contrib),
  or the nanotrack ONNX model files are missing/corrupt. In that case the
  old code silently failed to seed and the target never locked (stayed
  yellow). Now we:
    1. try to build TrackerNano (if available AND models load),
    2. otherwise fall back to cv2.TrackerCSRT (base OpenCV, no models),
    3. otherwise cv2.TrackerKCF.
  The chosen backend is printed once at startup. Tracking works on any of
  them; NanoTrack is preferred when present.

  Fix 2: periodic_reseed(frame)
  Fix 4: velocity() / _velocity_correct()
  Fix 5: scale_drifted(box)
"""

import os
import cv2
from collections import deque
from config import (
    MAX_COAST_FRAMES,
    NANO_MODEL_BACKBONE,
    NANO_MODEL_HEAD,
    NANO_EMA_POS_ALPHA,
    NANO_EMA_SIZE_ALPHA,
    NANO_MEDIAN_WINDOW,
    VEL_HIGH_THRESHOLD,
    SCALE_DRIFT_RATIO,
    VEL_HISTORY,
)


def _median(vals):
    s = sorted(vals)
    n = len(s)
    return s[n // 2] if n % 2 else (s[n//2-1] + s[n//2]) / 2.0


def _center(box):
    return ((box[0]+box[2])/2.0, (box[1]+box[3])/2.0)


# ── decide which tracker backend is usable, ONCE, at import time ────────────────
def _nano_available():
    if not hasattr(cv2, "TrackerNano_create"):
        return False
    # models must both exist and be non-empty
    for p in (NANO_MODEL_BACKBONE, NANO_MODEL_HEAD):
        if not (os.path.exists(p) and os.path.getsize(p) > 0):
            return False
    return True


def _pick_backend():
    """Return a string naming the backend we'll use: 'nano' | 'csrt' | 'kcf'."""
    if _nano_available():
        # verify it can actually construct (catches ABI / model mismatch)
        try:
            params = cv2.TrackerNano_Params()
            params.backbone = NANO_MODEL_BACKBONE
            params.neckhead = NANO_MODEL_HEAD
            _ = cv2.TrackerNano_create(params)
            print("[NANO] backend = TrackerNano (ONNX models loaded)")
            return "nano"
        except Exception as e:
            print(f"[NANO] TrackerNano present but failed to build ({e})")
    if hasattr(cv2, "TrackerCSRT_create"):
        print("[NANO] backend = TrackerCSRT (fallback — no NanoTrack/models)")
        return "csrt"
    if hasattr(cv2, "legacy") and hasattr(cv2.legacy, "TrackerCSRT_create"):
        print("[NANO] backend = legacy.TrackerCSRT (fallback)")
        return "csrt_legacy"
    if hasattr(cv2, "TrackerKCF_create"):
        print("[NANO] backend = TrackerKCF (fallback)")
        return "kcf"
    print("[NANO] WARNING: no usable tracker backend found in this OpenCV!")
    return "none"


_BACKEND = _pick_backend()


def _make_tracker():
    """Construct a fresh tracker instance using the chosen backend."""
    if _BACKEND == "nano":
        params = cv2.TrackerNano_Params()
        params.backbone = NANO_MODEL_BACKBONE
        params.neckhead = NANO_MODEL_HEAD
        return cv2.TrackerNano_create(params)
    if _BACKEND == "csrt":
        return cv2.TrackerCSRT_create()
    if _BACKEND == "csrt_legacy":
        return cv2.legacy.TrackerCSRT_create()
    if _BACKEND == "kcf":
        return cv2.TrackerKCF_create()
    raise RuntimeError("no tracker backend available")


class NanoTracker:
    SCANNING  = "SCANNING"
    LOCKED    = "LOCKED"
    COASTING  = "COASTING"
    LOST      = "LOST"

    def __init__(self):
        self._trk       = None
        self.state      = self.SCANNING
        self.box        = None
        self._raw_box   = None
        self.coast      = 0
        self._hist      = deque(maxlen=NANO_MEDIAN_WINDOW)
        self._ema_box   = None

        self._centers   = deque(maxlen=VEL_HISTORY)
        self._seed_area = None

    # ── seed ─────────────────────────────────────────────────────────────────
    def init(self, frame, box_xyxy):
        """
        box_xyxy: (x1,y1,x2,y2). On success -> state = LOCKED.
        Uses whichever backend _pick_backend() selected.
        """
        x1, y1, x2, y2 = (int(v) for v in box_xyxy)
        w = x2 - x1
        h = y2 - y1
        if w <= 0 or h <= 0:
            print(f"[NANO] bad seed box ({x1},{y1},{x2},{y2}) — skipped")
            self.state = self.SCANNING
            return
        try:
            self._trk = _make_tracker()
            self._trk.init(frame, (x1, y1, w, h))

            self._raw_box   = (x1, y1, x2, y2)
            self._ema_box   = [float(x1), float(y1), float(x2), float(y2)]
            self._hist.clear()
            self._hist.append([float(x1), float(y1), float(x2), float(y2)])
            self.box        = (x1, y1, x2, y2)
            self.coast      = 0
            self.state      = self.LOCKED
            self._seed_area = w * h
            self._centers.clear()
            print(f"[NANO] seeded OK ({_BACKEND})  box=({x1},{y1},{x2},{y2})  "
                  f"size=({w}x{h})")
        except Exception as e:
            print(f"[NANO] init EXCEPTION ({_BACKEND}): {e}")
            self._trk  = None
            self.state = self.SCANNING

    # ── per-frame update ──────────────────────────────────────────────────────
    def update(self, frame):
        if self._trk is None or self.state == self.SCANNING:
            return self._out(None)

        try:
            ok, rect = self._trk.update(frame)
        except Exception as e:
            print(f"[NANO] update EXCEPTION: {e}")
            ok = False

        if ok:
            x, y, w, h = int(rect[0]), int(rect[1]), int(rect[2]), int(rect[3])
            raw = (x, y, x+w, y+h)
            self._raw_box = raw
            self.coast    = 0
            self.state    = self.LOCKED

            raw = self._velocity_correct(raw)
            smoothed  = self._smooth(raw)
            self.box  = smoothed

            cx = (smoothed[0]+smoothed[2])//2
            cy = (smoothed[1]+smoothed[3])//2
            self._centers.append((cx, cy))

            return self._out(self.box, score=1.0)

        self.coast += 1
        if self.coast <= MAX_COAST_FRAMES:
            self.state = self.COASTING
            return self._out(self.box, score=0.0)

        self.reset()
        return self._out(None)

    # ── Fix 2: periodic re-seed ────────────────────────────────────────────────
    def periodic_reseed(self, frame):
        if self.box is None or self._trk is None:
            return False
        x1, y1, x2, y2 = self.box
        w, h = x2-x1, y2-y1
        if w <= 0 or h <= 0:
            return False
        try:
            new_trk = _make_tracker()
            new_trk.init(frame, (x1, y1, w, h))
            self._trk       = new_trk
            self._seed_area = w * h
            print(f"[NANO] periodic re-seed OK  box=({x1},{y1},{x2},{y2})")
            return True
        except Exception as e:
            print(f"[NANO] periodic_reseed EXCEPTION: {e}")
            return False

    # ── Fix 4: velocity correction ────────────────────────────────────────────
    def _velocity_correct(self, raw):
        if len(self._centers) < 2:
            return raw
        vx, vy, speed = self.velocity()
        if speed < VEL_HIGH_THRESHOLD:
            return raw

        pcx = int(self._centers[-1][0] + vx)
        pcy = int(self._centers[-1][1] + vy)
        bcx = (raw[0]+raw[2])//2
        bcy = (raw[1]+raw[3])//2

        dist = ((pcx-bcx)**2 + (pcy-bcy)**2)**0.5
        if dist > speed * 3:
            hw = (raw[2]-raw[0])//2
            hh = (raw[3]-raw[1])//2
            corrected = (pcx-hw, pcy-hh, pcx+hw, pcy+hh)
            print(f"[NANO] velocity correction  speed={speed:.1f}  dist={dist:.1f}")
            return corrected
        return raw

    def velocity(self):
        if len(self._centers) < 2:
            return 0.0, 0.0, 0.0
        dx = self._centers[-1][0] - self._centers[0][0]
        dy = self._centers[-1][1] - self._centers[0][1]
        n  = len(self._centers) - 1
        vx, vy = dx/n, dy/n
        return vx, vy, (vx**2 + vy**2)**0.5

    # ── Fix 5: scale drift detection ──────────────────────────────────────────
    def scale_drifted(self, box):
        if self._seed_area is None or self._seed_area == 0:
            return False
        x1, y1, x2, y2 = box
        curr_area = (x2-x1) * (y2-y1)
        ratio = curr_area / self._seed_area
        if ratio > SCALE_DRIFT_RATIO or ratio < 1/SCALE_DRIFT_RATIO:
            print(f"[NANO] scale drift  ratio={ratio:.2f}  "
                  f"seed={self._seed_area}  curr={curr_area}")
            return True
        return False

    # ── EMA + median smoothing ────────────────────────────────────────────────
    def _smooth(self, raw):
        self._hist.append([float(raw[0]), float(raw[1]),
                           float(raw[2]), float(raw[3])])

        mx1 = _median([b[0] for b in self._hist])
        my1 = _median([b[1] for b in self._hist])
        mx2 = _median([b[2] for b in self._hist])
        my2 = _median([b[3] for b in self._hist])
        mcx = (mx1+mx2)/2.0;  mcy = (my1+my2)/2.0
        mw  = mx2-mx1;        mh  = my2-my1

        if self._ema_box is None:
            self._ema_box = [mx1, my1, mx2, my2]
            return self._ema_to_xyxy()

        cx, cy = _center(self._ema_box)
        ew = self._ema_box[2]-self._ema_box[0]
        eh = self._ema_box[3]-self._ema_box[1]

        jump  = ((mcx-cx)**2 + (mcy-cy)**2)**0.5
        a_pos = NANO_EMA_POS_ALPHA
        if jump > 60:
            a_pos = min(0.85, NANO_EMA_POS_ALPHA + 0.4)

        ncx = cx + a_pos               * (mcx - cx)
        ncy = cy + a_pos               * (mcy - cy)
        nw  = ew + NANO_EMA_SIZE_ALPHA * (mw  - ew)
        nh  = eh + NANO_EMA_SIZE_ALPHA * (mh  - eh)

        self._ema_box = [ncx-nw/2, ncy-nh/2, ncx+nw/2, ncy+nh/2]
        return self._ema_to_xyxy()

    def _ema_to_xyxy(self):
        b = self._ema_box
        return (int(b[0]), int(b[1]), int(b[2]), int(b[3]))

    # ── reset ─────────────────────────────────────────────────────────────────
    def reset(self):
        self._trk      = None
        self.state     = self.SCANNING
        self.box       = None
        self._raw_box  = None
        self._ema_box  = None
        self.coast     = 0
        self._hist.clear()
        self._centers.clear()
        self._seed_area = None

    # ── output dict ───────────────────────────────────────────────────────────
    def _out(self, box, score=0.0):
        if box is None:
            return {"state": self.state, "box": None,
                    "center": None, "score": 0.0}
        b = (int(box[0]), int(box[1]), int(box[2]), int(box[3]))
        return {
            "state":  self.state,
            "box":    b,
            "center": ((b[0]+b[2])//2, (b[1]+b[3])//2),
            "score":  float(score),
        }

    # ── compatibility properties ──────────────────────────────────────────────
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

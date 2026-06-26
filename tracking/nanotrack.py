"""
tracking/nanotrack.py  —  NanoTrack v2 + EMA smoothing
=======================================================
NanoTrack gives raw bbox every frame — jittery + unstable size.
EMA + median window (same as Tracker) applied on top fixes both.

Added:
  Fix 2: periodic_reseed(frame) — call from main.py every N frames
  Fix 4: velocity tracking — exposes velocity() for fast-move handling
  Fix 5: scale_drifted(box)  — call from main.py to detect size drift
"""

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

        # Fix 4 — velocity tracking
        self._centers   = deque(maxlen=VEL_HISTORY)
        self._seed_area = None    # Fix 5 — area at seed time

    # ── seed ─────────────────────────────────────────────────────────────────
    def init(self, frame, box_xyxy):
        """
        box_xyxy: (x1,y1,x2,y2)
        cv2.TrackerNano.init() returns None — that is normal, not an error.
        """
        x1, y1, x2, y2 = (int(v) for v in box_xyxy)
        w = x2 - x1
        h = y2 - y1
        if w <= 0 or h <= 0:
            print(f"[NANO] bad seed box ({x1},{y1},{x2},{y2}) — skipped")
            return
        try:
            params = cv2.TrackerNano_Params()
            params.backbone = NANO_MODEL_BACKBONE
            params.neckhead = NANO_MODEL_HEAD
            self._trk = cv2.TrackerNano_create(params)
            self._trk.init(frame, (x1, y1, w, h))

            self._raw_box  = (x1, y1, x2, y2)
            self._ema_box  = [float(x1), float(y1), float(x2), float(y2)]
            self._hist.clear()
            self._hist.append([float(x1), float(y1), float(x2), float(y2)])
            self.box       = (x1, y1, x2, y2)
            self.coast     = 0
            self.state     = self.LOCKED
            self._seed_area = w * h          # Fix 5
            self._centers.clear()            # Fix 4
            print(f"[NANO] seeded OK  box=({x1},{y1},{x2},{y2})  size=({w}x{h})")
        except Exception as e:
            print(f"[NANO] init EXCEPTION: {e}")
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

            # Fix 4 — velocity: apply prediction correction on fast moves
            raw = self._velocity_correct(raw)

            smoothed  = self._smooth(raw)
            self.box  = smoothed

            # Fix 4 — update center history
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

    # ── Fix 2: periodic re-seed — call from main.py every RESEED_EVERY frames ─
    def periodic_reseed(self, frame):
        """
        Re-initialise NanoTrack with current smoothed box.
        Keeps correlation template fresh — prevents drift over time.
        Only call when Re-ID confirmed same object.
        """
        if self.box is None or self._trk is None:
            return False
        x1, y1, x2, y2 = self.box
        w, h = x2-x1, y2-y1
        if w <= 0 or h <= 0:
            return False
        try:
            params = cv2.TrackerNano_Params()
            params.backbone = NANO_MODEL_BACKBONE
            params.neckhead = NANO_MODEL_HEAD
            new_trk = cv2.TrackerNano_create(params)
            new_trk.init(frame, (x1, y1, w, h))
            self._trk       = new_trk
            self._seed_area = w * h     # Fix 5 — update scale reference
            print(f"[NANO] periodic re-seed OK  frame box=({x1},{y1},{x2},{y2})")
            return True
        except Exception as e:
            print(f"[NANO] periodic_reseed EXCEPTION: {e}")
            return False

    # ── Fix 4: velocity correction ────────────────────────────────────────────
    def _velocity_correct(self, raw):
        """
        If drone is moving fast and NanoTrack result looks wrong,
        use velocity prediction to correct the position.
        """
        if len(self._centers) < 2:
            return raw
        vx, vy, speed = self.velocity()
        if speed < VEL_HIGH_THRESHOLD:
            return raw   # slow move — trust NanoTrack directly

        # predicted center from velocity
        pcx = int(self._centers[-1][0] + vx)
        pcy = int(self._centers[-1][1] + vy)

        # actual center from NanoTrack
        bcx = (raw[0]+raw[2])//2
        bcy = (raw[1]+raw[3])//2

        dist = ((pcx-bcx)**2 + (pcy-bcy)**2)**0.5
        if dist > speed * 3:
            # NanoTrack jumped too far from predicted — trust velocity
            hw = (raw[2]-raw[0])//2
            hh = (raw[3]-raw[1])//2
            corrected = (pcx-hw, pcy-hh, pcx+hw, pcy+hh)
            print(f"[NANO] velocity correction  speed={speed:.1f}  dist={dist:.1f}")
            return corrected
        return raw

    # ── Fix 4: velocity — exposed for main.py ─────────────────────────────────
    def velocity(self):
        """Returns (vx, vy, speed) in px/frame averaged over history."""
        if len(self._centers) < 2:
            return 0.0, 0.0, 0.0
        dx = self._centers[-1][0] - self._centers[0][0]
        dy = self._centers[-1][1] - self._centers[0][1]
        n  = len(self._centers) - 1
        vx, vy = dx/n, dy/n
        return vx, vy, (vx**2 + vy**2)**0.5

    # ── Fix 5: scale drift detection — call from main.py ─────────────────────
    def scale_drifted(self, box):
        """
        Returns True if current bbox area has drifted too far from seed area.
        Indicates drone moved significantly closer/farther → re-seed needed.
        """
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

    # ── EMA + median smoothing (unchanged) ────────────────────────────────────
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
            return {"state": self.state, "box": None, "center": None, "score": 0.0}
        b = (int(box[0]), int(box[1]), int(box[2]), int(box[3]))
        return {
            "state":  self.state,
            "box":    b,
            "center": ((b[0]+b[2])//2, (b[1]+b[3])//2),
            "score":  float(score),
        }

    # ── compatibility properties ───────────────────────────────────────────────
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
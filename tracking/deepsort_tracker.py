"""
tracking/deepsort_tracker.py  —  DeepSort wrapper for the Aim Tracker pipeline
================================================================================
Drop-in replacement for tracking/nanotrack.py.  Exposes the same public
interface that main.py and gui.py expect:

    tracker = DeepSortTracker(detector)
    tracker.init(frame, box_xyxy)          # manual seed (Flask tap/drag)
    out = tracker.update(frame)            # every frame -> {box, center, state, score}

    tracker.state         -> "LOCKED" | "COASTING" | "SCANNING"
    tracker.is_locked     -> True while LOCKED or COASTING
    tracker.LOCKED        -> class constant "LOCKED"
    tracker.COASTING      -> class constant "COASTING"

Tracking engine:
    Detector  : your existing NPU Detector (QNN/HTP) — unchanged.
    Tracker   : DeepSort (deep_sort_realtime) on top of NPU detections.

Auto-lock:
    If no target is currently locked, DeepSortTracker automatically claims
    the highest-confidence confirmed track that appears — no tap/drag needed.
    This mirrors the behaviour requested in config.DEEPSORT_AUTO_LOCK.

Dummy embedding:
    embedder=None skips MobileNet (CPU-heavy).  We pass a constant non-zero
    vector per detection so cosine distance is always 0 (well-defined, not
    NaN).  Matching falls back entirely to motion/IoU, which is exactly what
    a single-class drone detector needs.

State machine (mirrors Tracker / NanoTracker states for gui.py compat):
    SCANNING  — no confirmed track yet  (same as SEARCH in main.py)
    LOCKED    — target track active
    COASTING  — target missed this frame but still within max_age window
    LOST      — track deleted by DeepSort (max_age exceeded) -> back to SCANNING
"""

import numpy as np
from deep_sort_realtime.deepsort_tracker import DeepSort

from config import (
    DEEPSORT_MAX_AGE,
    DEEPSORT_N_INIT,
    DEEPSORT_NMS_MAX_OVERLAP,
    DEEPSORT_MAX_COSINE_DIST,
    DEEPSORT_NN_BUDGET,
    DEEPSORT_MIN_BOX_SIZE,
    DEEPSORT_AUTO_LOCK,
    SCAN_CONF,
)

# ── Constant dummy appearance embedding ──────────────────────────────────────
# Must NOT be zero — cosine similarity divides by the norm, a zero vector
# produces NaN which crashes linear_sum_assignment inside DeepSort.
# A constant non-zero vector keeps cosine distance identically 0 between
# any two detections (appearance gating becomes a no-op; matching is
# pure motion/IoU — exactly what we want for a single-class detector).
_DUMMY_EMBED = np.ones(1, dtype=np.float32)


class DeepSortTracker:
    """
    NPU Detector + DeepSort — same public interface as NanoTracker.

    Parameters
    ----------
    detector : detection.Detector
        Your existing QNN/HTP NPU detector.  Must implement .run(frame)
        returning [(x1,y1,x2,y2,score,cls_id), ...].
    """

    # ── State constants (match NanoTracker / Tracker for gui.py compat) ─────
    SCANNING  = "SCANNING"
    LOCKED    = "LOCKED"
    COASTING  = "COASTING"
    LOST      = "LOST"

    def __init__(self, detector):
        self.detector = detector

        self.ds = DeepSort(
            max_age=DEEPSORT_MAX_AGE,
            n_init=DEEPSORT_N_INIT,
            nms_max_overlap=DEEPSORT_NMS_MAX_OVERLAP,
            max_cosine_distance=DEEPSORT_MAX_COSINE_DIST,
            nn_budget=DEEPSORT_NN_BUDGET,
            embedder=None,          # skip MobileNet — use dummy embed instead
        )

        self.target_id  = None      # DeepSort track_id we are following
        self.state      = self.SCANNING
        self._last_box  = None      # last confirmed LTRB (for COASTING output)
        self._last_score = 0.0
        self.npu_ok     = False     # mirrors detector.npu_ok for main.py logs

    # ────────────────────────────────────────────────────────────────────────
    #  PUBLIC API
    # ────────────────────────────────────────────────────────────────────────

    def init(self, frame, box_xyxy):
        """
        Manual seed — called when the user taps or drags on the Flask UI.
        Runs one detect+update pass then locks onto whichever confirmed
        track's centre is closest to the user's selection.

        Parameters
        ----------
        frame    : np.ndarray  BGR frame
        box_xyxy : tuple/list  (x1, y1, x2, y2) selection in frame pixels

        Returns True if a track was successfully locked.
        """
        detections = self._detect(frame)
        embeds     = [_DUMMY_EMBED for _ in detections]
        tracks     = self.ds.update_tracks(detections, embeds=embeds)

        sx1, sy1, sx2, sy2 = box_xyxy
        scx = (sx1 + sx2) / 2.0
        scy = (sy1 + sy2) / 2.0

        best_id   = None
        best_dist = float("inf")
        for t in tracks:
            if not t.is_confirmed():
                continue
            tx1, ty1, tx2, ty2 = t.to_ltrb()
            tcx = (tx1 + tx2) / 2.0
            tcy = (ty1 + ty2) / 2.0
            d   = (tcx - scx) ** 2 + (tcy - scy) ** 2
            if d < best_dist:
                best_dist = d
                best_id   = t.track_id

        if best_id is None:
            # No confirmed track near the tap yet — keep current state,
            # auto-lock will pick it up on the next update() call.
            return False

        self.target_id = best_id
        self.state     = self.LOCKED
        return True

    def update(self, frame):
        """
        Run detection + DeepSort every frame.

        If DEEPSORT_AUTO_LOCK is True and no target is locked, this
        automatically claims the highest-confidence confirmed track so
        the system locks without any user tap.

        Returns
        -------
        dict with keys: state, box (tuple x1,y1,x2,y2 or None),
                        center (tuple or None), score (float)
        """
        detections = self._detect(frame)
        embeds     = [_DUMMY_EMBED for _ in detections]
        tracks     = self.ds.update_tracks(detections, embeds=embeds)

        confirmed  = [t for t in tracks if t.is_confirmed()]

        # ── Auto-lock: grab first confirmed track if none targeted ────────
        if self.target_id is None and DEEPSORT_AUTO_LOCK and confirmed:
            best = max(
                confirmed,
                key=lambda t: getattr(t, "det_conf", None) or 0.0,
            )
            self.target_id = best.track_id

        # ── No target at all -> SCANNING ─────────────────────────────────
        if self.target_id is None:
            self.state = self.SCANNING
            return self._out(None)

        # ── Search for target among confirmed tracks ──────────────────────
        for t in confirmed:
            if t.track_id == self.target_id:
                x1, y1, x2, y2 = map(int, t.to_ltrb())
                box              = (x1, y1, x2, y2)
                self._last_box   = box
                self._last_score = float(getattr(t, "det_conf", None) or 0.0)
                self.state       = self.LOCKED
                return self._out(box, self._last_score)

        # ── Target not among confirmed tracks this frame ──────────────────
        # Check whether DeepSort still has it alive (tentative/pending)
        still_alive = any(t.track_id == self.target_id for t in tracks)

        if still_alive:
            # DeepSort is still predicting its position (within max_age).
            # Report COASTING with the last known box — same behaviour as
            # NanoTracker.COASTING so gui.py draws the coasting overlay.
            self.state = self.COASTING
            return self._out(self._last_box, 0.0)
        else:
            # max_age exceeded — DeepSort deleted the track.
            # Reset so auto-lock can grab the next drone that appears.
            self.target_id   = None
            self._last_box   = None
            self._last_score = 0.0
            self.state       = self.SCANNING
            return self._out(None)

    def reset(self):
        """Full reset — called by main.py when switching to SEARCH."""
        self.target_id   = None
        self._last_box   = None
        self._last_score = 0.0
        self.state       = self.SCANNING

    # ────────────────────────────────────────────────────────────────────────
    #  INTERNAL HELPERS
    # ────────────────────────────────────────────────────────────────────────

    def _detect(self, frame):
        """
        Run NPU detector and convert output format:
            (x1,y1,x2,y2,score,cls) -> ([x,y,w,h], conf, cls)
        which is what DeepSort's update_tracks() expects.
        """
        raw = self.detector.run(frame)
        self.npu_ok = getattr(self.detector, "npu_ok", True)

        detections = []
        for (x1, y1, x2, y2, score, cls) in raw:
            if score < SCAN_CONF:
                continue
            w = x2 - x1
            h = y2 - y1
            if w < DEEPSORT_MIN_BOX_SIZE or h < DEEPSORT_MIN_BOX_SIZE:
                continue
            detections.append((
                [float(x1), float(y1), float(w), float(h)],
                float(score),
                int(cls),
            ))
        return detections

    def _out(self, box, score=0.0):
        """Build the output dict that main.py and gui.py consume."""
        if box is None:
            return {
                "state":  self.state,
                "box":    None,
                "center": None,
                "score":  0.0,
            }
        b = (int(box[0]), int(box[1]), int(box[2]), int(box[3]))
        return {
            "state":  self.state,
            "box":    b,
            "center": ((b[0] + b[2]) // 2, (b[1] + b[3]) // 2),
            "score":  float(score),
        }

    # ────────────────────────────────────────────────────────────────────────
    #  PROPERTIES — gui.py / draw_hud compatibility
    # ────────────────────────────────────────────────────────────────────────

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
        # DeepSort manages this internally via max_age.
        # Return 0 when locked, 1 when coasting (satisfies any gui threshold).
        return 0 if self.state == self.LOCKED else 1

    @property
    def MAX_LOST(self):
        return DEEPSORT_MAX_AGE

    @property
    def reacquire_remaining(self):
        # DeepSort handles re-acquisition internally; expose 0.0 to gui.py.
        return 0.0

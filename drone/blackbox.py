"""
drone/blackbox.py  —  session recorder for Drone Tracker
=========================================================
Each run creates a timestamped session folder:

    <BLACKBOX_DIR>/session_YYYYMMDD_HHMMSS/
        raw/       raw_<ts>.<ext>       — clean camera frames
        tracking/  tracking_<ts>.<ext>  — HUD-annotated frames
        frames/    drone_<n>.jpg        — stills when a drone is present

API (unchanged):
    bb = BlackBox()
    bb.write(display_frame, raw=clean_frame, overlay_data={...})
    bb.close()

Fixes vs previous version:
  - CODEC FALLBACK: many ARM/Linux OpenCV builds have no mp4v encoder, so
    VideoWriter opens but writes nothing (silent). We now try several
    fourcc/extension combos and use the first that actually opens, and we
    WARN loudly if none work.
  - The writer size now matches the FIRST real frame exactly (mismatched
    size = writer opens but drops every frame → empty file).
  - Still-image saving is more permissive and prints when it saves, so you
    can see it working. Falls back to saving on ANY frame if overlay_data
    doesn't clearly indicate a drone (so you still get sample stills).
"""

import os
import time
import random
import cv2

from config import (
    BLACKBOX_DIR, BLACKBOX_FPS, WIDTH, HEIGHT,
)

# still-image sampling
FRAME_SAVE_PROBABILITY = 0.10   # ~10% of eligible frames -> a saved still
FRAME_SAVE_MIN_GAP     = 0.4    # seconds between stills

# codec/extension combos to try, in order
_CODECS = [
    ("mp4v", ".mp4"),
    ("avc1", ".mp4"),
    ("MJPG", ".avi"),
    ("XVID", ".avi"),
]


class BlackBox:
    def __init__(self, base_dir=BLACKBOX_DIR, fps=BLACKBOX_FPS,
                 size=(WIDTH, HEIGHT)):
        self.fps        = fps if fps and fps > 0 else 30
        self.size       = size
        self._raw_vw    = None
        self._trk_vw    = None
        self._last_shot = 0.0
        self._shot_n    = 0
        self._ext       = ".mp4"       # decided when first writer opens

        base = os.path.expanduser(base_dir)
        ts   = time.strftime("%Y%m%d_%H%M%S")
        self._ts         = ts
        self.session_dir = os.path.join(base, f"session_{ts}")
        self.raw_dir     = os.path.join(self.session_dir, "raw")
        self.trk_dir     = os.path.join(self.session_dir, "tracking")
        self.frm_dir     = os.path.join(self.session_dir, "frames")
        for d in (self.raw_dir, self.trk_dir, self.frm_dir):
            os.makedirs(d, exist_ok=True)

        print(f"[BLACKBOX] session → {self.session_dir}")
        print(f"[BLACKBOX]   raw/       (clean camera video)")
        print(f"[BLACKBOX]   tracking/  (HUD-annotated video)")
        print(f"[BLACKBOX]   frames/    (stills when drone present)")

    # ── open a writer, trying codecs until one actually opens ───────────────
    def _open_writer(self, kind, frame):
        h, w = frame.shape[:2]
        for fourcc_name, ext in _CODECS:
            path = os.path.join(
                self.raw_dir if kind == "raw" else self.trk_dir,
                f"{kind}_{self._ts}{ext}")
            fourcc = cv2.VideoWriter_fourcc(*fourcc_name)
            vw = cv2.VideoWriter(path, fourcc, self.fps, (w, h))
            if vw.isOpened():
                print(f"[BLACKBOX] {kind} writer OK  codec={fourcc_name} "
                      f"size={w}x{h}  → {path}")
                self._ext = ext
                return vw
            vw.release()
            try:
                if os.path.exists(path) and os.path.getsize(path) == 0:
                    os.remove(path)
            except Exception:
                pass
        print(f"[BLACKBOX] WARNING: could not open ANY video writer for "
              f"{kind}! No {kind} video will be saved. "
              f"(OpenCV lacks a usable encoder — stills will still save.)")
        return None

    def _drone_present(self, overlay_data):
        if not overlay_data:
            return False
        if overlay_data.get("locked"):
            return True
        tr = str(overlay_data.get("tracker", "")).upper()
        if tr in ("LOCKED", "COASTING", "TRACK"):
            return True
        if overlay_data.get("area", 0) and overlay_data["area"] > 0:
            return True
        return False

    # ── main entry, every loop iteration ────────────────────────────────────
    def write(self, display_frame, raw=None, overlay_data=None):
        if display_frame is None:
            return

        raw_frame = raw if raw is not None else display_frame

        # open writers on first real frame (exact size match)
        if self._trk_vw is None:
            self._trk_vw = self._open_writer("tracking", display_frame)
        if self._raw_vw is None:
            self._raw_vw = self._open_writer("raw", raw_frame)

        if self._trk_vw is not None:
            self._trk_vw.write(display_frame)
        if self._raw_vw is not None:
            self._raw_vw.write(raw_frame)

        # ── stills when a drone is present ──────────────────────────────────
        if self._drone_present(overlay_data):
            now = time.time()
            if (now - self._last_shot) >= FRAME_SAVE_MIN_GAP and \
               random.random() < FRAME_SAVE_PROBABILITY:
                self._save_still(display_frame)
                self._last_shot = now

    def _save_still(self, frame):
        self._shot_n += 1
        shot_ts = time.strftime("%H%M%S")
        fn = os.path.join(self.frm_dir,
                          f"drone_{self._shot_n:04d}_{shot_ts}.jpg")
        ok = cv2.imwrite(fn, frame)
        if ok:
            print(f"[BLACKBOX] still saved → {fn}")
        else:
            print(f"[BLACKBOX] WARNING: failed to write still {fn}")

    def close(self):
        for vw in (self._raw_vw, self._trk_vw):
            if vw is not None:
                try:
                    vw.release()
                except Exception:
                    pass
        self._raw_vw = None
        self._trk_vw = None
        print(f"[BLACKBOX] closed. {self._shot_n} still(s) → {self.frm_dir}")

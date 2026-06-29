"""
drone/blackbox.py  —  Flight recorder: RAW + HUD video + JSON telemetry
=======================================================================
Per flight segment writes:
    flight_<ts>_raw.mp4   →  clean camera frames (no overlay)
    flight_<ts>_hud.mp4   →  display frames (with overlay)
    flight_<ts>_log.json  →  per-frame telemetry + summary + keyframes
    frames/<event>.jpg    →  key-event snapshots (raw)
"""

import cv2
import time
import os
import json
import threading

from config import BLACKBOX_DIR, BLACKBOX_FPS, BLACKBOX_MAX_MIN, WIDTH, HEIGHT


class BlackBox:
    def __init__(self,
                 output_dir:  str = BLACKBOX_DIR,
                 fps:         int = BLACKBOX_FPS,
                 width:       int = WIDTH,
                 height:      int = HEIGHT,
                 max_minutes: int = BLACKBOX_MAX_MIN):
        self.output_dir   = os.path.expanduser(output_dir)
        self.fps          = fps
        self.width        = width
        self.height       = height
        self._size_locked = False
        self.max_frames   = fps * 60 * max_minutes

        self._writer      = None     # raw stream (no overlay)
        self._hud_writer  = None     # hud stream (with overlay)
        self._lock        = threading.Lock()
        self._frame_count = 0
        self._raw_file    = None
        self._hud_file    = None
        self._log_file    = None
        self._log_data    = []
        self._start_time  = time.time()
        self._key_frames  = []
        self._last_state  = {}

        os.makedirs(self.output_dir, exist_ok=True)
        os.makedirs(os.path.join(self.output_dir, "frames"), exist_ok=True)
        print(f"[BLACKBOX] Output dir: {self.output_dir}")

    # ── writer ────────────────────────────────────────────────────────────────
    def _open_writer(self, path, size):
        for fourcc_str, ext in (("mp4v", ".mp4"), ("XVID", ".avi"), ("MJPG", ".avi")):
            p      = os.path.splitext(path)[0] + ext
            fourcc = cv2.VideoWriter_fourcc(*fourcc_str)
            wr     = cv2.VideoWriter(p, fourcc, self.fps, size)
            if wr.isOpened():
                if fourcc_str != "mp4v":
                    print(f"[BLACKBOX] mp4v unavailable, using {fourcc_str}")
                return wr, p
            wr.release()
        print(f"[BLACKBOX] ERROR: no working codec for {path}")
        return None, path

    def _new_writer(self):
        ts       = time.strftime("%Y%m%d_%H%M%S")
        size     = (self.width, self.height)

        raw_path = os.path.join(self.output_dir, f"flight_{ts}_raw.mp4")
        hud_path = os.path.join(self.output_dir, f"flight_{ts}_hud.mp4")

        raw_writer, raw_final = self._open_writer(raw_path, size)
        hud_writer, hud_final = self._open_writer(hud_path, size)

        self._raw_file    = raw_final
        self._hud_file    = hud_final
        self._log_file    = raw_final.replace("_raw.mp4", "_log.json") \
                                     .replace("_raw.avi", "_log.json")
        self._frame_count = 0
        self._log_data    = []
        self._start_time  = time.time()
        self._key_frames  = []

        print(f"[BLACKBOX] Recording RAW: {raw_final}")
        print(f"[BLACKBOX] Recording HUD: {hud_final}")
        print(f"[BLACKBOX] Log:           {self._log_file}")
        return raw_writer, hud_writer

    def _fit(self, frame):
        h, w = frame.shape[:2]
        if (w, h) != (self.width, self.height):
            return cv2.resize(frame, (self.width, self.height))
        return frame

    # ── write ─────────────────────────────────────────────────────────────────
    def write(self, frame, hud_frame=None, overlay_data: dict = None):
        """
        Write one frame pair.
          frame     : raw camera frame (no overlay)
          hud_frame : display frame with overlay drawn on it.
                      If None, falls back to raw (no overlay recorded for HUD).
        """
        if frame is None:
            return
        d = overlay_data or {}

        # lock real size from first frame
        if not self._size_locked:
            self.height, self.width = frame.shape[:2]
            self._size_locked = True
            print(f"[BLACKBOX] Frame size locked: {self.width}x{self.height}")

        raw = self._fit(frame)
        hud = self._fit(hud_frame if hud_frame is not None else frame)

        armed   = d.get("armed",   False)
        follow  = d.get("follow",  False)
        locked  = d.get("locked",  False)
        volt    = d.get("volt",    0.0)
        ch3     = d.get("ch3",     1500)
        tracker = d.get("tracker", "IDLE")
        motors  = (list(d.get("motors", [0]*4)) + [0,0,0,0])[:4]
        roll    = d.get("roll",    0.0)
        pitch   = d.get("pitch",   0.0)
        yaw     = d.get("yaw",     0.0)
        dx      = d.get("dx",      0)
        dy      = d.get("dy",      0)
        fps_val = d.get("fps",     0.0)
        area    = d.get("area",    0)
        ch1     = d.get("ch1",     1500)
        ch2     = d.get("ch2",     1500)
        ch4     = d.get("ch4",     1500)
        algo    = d.get("algo",    "")

        ts_str  = time.strftime("%Y-%m-%d %H:%M:%S")
        elapsed = round(time.time() - self._start_time, 2)

        with self._lock:
            if self._writer is None:
                self._writer, self._hud_writer = self._new_writer()

            if self._writer is not None:
                self._writer.write(raw)
            if self._hud_writer is not None:
                self._hud_writer.write(hud)

            self._frame_count += 1

            entry = {
                "t":       elapsed,
                "frame":   self._frame_count,
                "ts":      ts_str,
                "armed":   armed,
                "follow":  follow,
                "locked":  locked,
                "tracker": tracker,
                "algo":    algo,
                "volt":    round(volt,  2),
                "ch1": ch1, "ch2": ch2, "ch3": ch3, "ch4": ch4,
                "motors":  motors,
                "roll":    round(roll,  1),
                "pitch":   round(pitch, 1),
                "yaw":     round(yaw,   1),
                "dx": dx, "dy": dy,
                "area":    area,
                "fps":     round(fps_val, 1),
            }
            self._log_data.append(entry)

            # ── key-event snapshots ───────────────────────────────────────────
            prev    = self._last_state
            is_key  = False
            reasons = []

            if not prev.get("armed")  and armed:      reasons.append("ARMED");         is_key = True
            if     prev.get("armed")  and not armed:  reasons.append("DISARMED");      is_key = True
            if not prev.get("follow") and follow:     reasons.append("AUTO_ON");       is_key = True
            if     prev.get("follow") and not follow: reasons.append("AUTO_OFF");      is_key = True
            if not prev.get("locked") and locked:     reasons.append("TARGET_LOCKED"); is_key = True
            if     prev.get("locked") and not locked: reasons.append("TARGET_LOST");   is_key = True
            if "LOST" in tracker and "LOST" not in prev.get("tracker", ""):
                                                      reasons.append("TRACKER_LOST");  is_key = True
            if volt > 0 and volt < 11.0 and prev.get("volt", 99) >= 11.0:
                                                      reasons.append("LOW_BATTERY");   is_key = True
            if self._frame_count % (self.fps * 5) == 0:
                                                      reasons.append("PERIODIC");      is_key = True

            if is_key:
                kf_name = f"frame_{elapsed:.1f}s_{'_'.join(reasons)}.jpg"
                kf_path = os.path.join(self.output_dir, "frames", kf_name)
                cv2.imwrite(kf_path, raw)   # save clean raw frame
                entry["keyframe"]         = kf_name
                entry["keyframe_reasons"] = reasons
                self._key_frames.append({
                    "t": elapsed, "file": kf_name, "reasons": reasons})
                print(f"[BLACKBOX] Key frame: {kf_name}")

            self._last_state = entry

            # flush JSON every 5 seconds
            if self._frame_count % (self.fps * 5) == 0:
                self._flush_log()

            # rotate file every max_frames
            if self._frame_count >= self.max_frames:
                self._writer.release()
                self._hud_writer.release()
                self._flush_log()
                self._writer, self._hud_writer = self._new_writer()

    # ── log ───────────────────────────────────────────────────────────────────
    def _flush_log(self):
        if not self._log_file or not self._log_data:
            return
        output = {
            "summary":   self._make_summary(),
            "keyframes": self._key_frames,
            "frames":    self._log_data,
        }
        try:
            with open(self._log_file, 'w') as fh:
                json.dump(output, fh, indent=2)
        except Exception as e:
            print(f"[BLACKBOX] Log flush error: {e}")

    def _make_summary(self):
        if not self._log_data:
            return {}
        locked_frames = [e for e in self._log_data if e["locked"]]
        volts = [e["volt"] for e in self._log_data if e["volt"] > 0]
        return {
            "total_frames":       len(self._log_data),
            "duration_s":         round(self._log_data[-1]["t"], 1),
            "armed_frames":       sum(1 for e in self._log_data if e["armed"]),
            "follow_frames":      sum(1 for e in self._log_data if e["follow"]),
            "locked_frames":      len(locked_frames),
            "volt_min":           round(min(volts), 2) if volts else 0,
            "volt_max":           round(max(volts), 2) if volts else 0,
            "tracker_lost_count": sum(1 for e in self._log_data
                                      if "LOST" in e.get("tracker", "")),
            "keyframe_count":     len(self._key_frames),
        }

    # ── stop ──────────────────────────────────────────────────────────────────
    def stop(self):
        with self._lock:
            if self._writer:
                self._writer.release()
                self._writer = None
            if self._hud_writer:
                self._hud_writer.release()
                self._hud_writer = None
            self._flush_log()
        print(f"[BLACKBOX] RAW:    {self._raw_file}")
        print(f"[BLACKBOX] HUD:    {self._hud_file}")
        print(f"[BLACKBOX] Log:    {self._log_file}")
        print(f"[BLACKBOX] Frames: {self.output_dir}/frames/")

    def current_file(self):
        return self._raw_file

    def current_hud_file(self):
        return self._hud_file
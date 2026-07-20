"""
main.py  —  Drone Aim Tracker  (NanoTrack backend, headless + Flask stream)
==========================================================================
Tracking backend: NPU Detector (QNN/HTP, phase1_qnn.bin) for detection +
NanoTracker (tracking/nanotrack.py) for per-frame tracking.
DeepSORT has been removed entirely.

NPU vs CAMERA ordering (THE FIX — unchanged):
  On the Q6A, libcamera's software-ISP debayer runs on the GPU/EGL render
  node (FD643) and its DMA path competes with the DSP fastrpc transport.
  If the camera opens FIRST, qnn_open fails with 0x80000406.
  main() therefore runs a WARM-UP inference BEFORE open_source() starts
  libcamera. Once the DSP session is up, the camera coming online afterwards
  does not tear it down.

CH8 THREE-STATE MODE (via drone/command_sender.py):
  STANDBY   (CH8 < TRACK_LOW)          : detection + tracking fully OFF
  SEARCHING (TRACK_LOW..TRACK_HIGH)    : detection ON, find & lock target
  ENGAGED   (CH8 > TRACK_HIGH)         : tracking + ML auto control

Pipeline (per frame):
  1. SCANNING  -> run NPU detector every frame looking for a detection
                  >= SCAN_CONF. On hit -> NanoTracker.init(frame, box)
                  -> state becomes LOCKED.
  2. LOCKED/COASTING -> NanoTracker.update(frame) tracks every frame
                  (fast, no NPU call). Every YOLO_VERIFY_EVERY frames,
                  the NPU detector re-runs on the ROI around the current
                  box to re-verify/re-seed the tracker (drift correction).
  3. Manual override: Flask tap/drag calls tracker.init(frame, box)
                  directly, same as an auto-detect seed.
  4. If NanoTracker reports LOST (coast exceeded) -> full reset back to
                  SCANNING, so YOLO restarts full-frame detection.
  5. HUD drawn on display frame, pushed to Flask MJPEG stream.
  6. BlackBox writes display (tracking/) + raw frame (raw/).

State machine (mirrors NanoTracker's internal state):
  SCANNING  — no lock yet; YOLO runs every frame over the full frame
  LOCKED    — NanoTrack actively tracking; YOLO only re-verifies periodically
  COASTING  — NanoTrack missed this frame, within max coast window
  -> back to SCANNING when coast exceeded (YOLO restarts)
"""

import os
import sys
import time
import traceback

import cv2
import numpy as np

from config import (
    WIDTH, HEIGHT, ENABLE_DRONE,
    ENABLE_FLASK_STREAM, FLASK_HOST, FLASK_PORT,
    ENABLE_REID_EXTRAS,
    SCAN_CONF,
    YOLO_VERIFY_EVERY,
    ROI_EXPAND_FACTOR,
)
from camera import open_source, CameraThread, apply_rotation
from detection import Detector, CLASSES
from tracking.nanotrack import NanoTracker
from gui import draw_hud, draw_zoom_inset, draw_timeline
from drone.blackbox import BlackBox
from drone.flight_logger import FlightLogger
from flask_stream import FrameBuffer, SelectionQueue, start_flask

if ENABLE_REID_EXTRAS:
    from tracking.reid_extras import ReIDEncoder, TemplateBank, VelocityTracker, auto_bbox

HAVE_SENDER = False
if ENABLE_DRONE:
    try:
        from drone.command_sender import CommandSender
        HAVE_SENDER = True
    except Exception as e:
        print(f"[MAIN] command_sender unavailable ({e}) — vision-only mode")


# ─────────────────────────────────────────────────────────────────────────────
#  UTILITIES
# ─────────────────────────────────────────────────────────────────────────────

class FPSCounter:
    def __init__(self, avg_over=30):
        self.ts = []
        self.avg_over = avg_over

    def tick(self):
        self.ts.append(time.perf_counter())
        if len(self.ts) > self.avg_over:
            self.ts.pop(0)

    def fps(self):
        if len(self.ts) < 2:
            return 0.0
        el = self.ts[-1] - self.ts[0]
        return (len(self.ts) - 1) / el if el > 0 else 0.0


class AlgoLogger:
    def __init__(self):
        self._last = None

    def log(self, algo_id, extra=""):
        if algo_id == self._last:
            return
        self._last = algo_id
        ts = time.strftime("%H:%M:%S")
        labels = {
            "SEARCH": "YOLO SEARCHING    — looking for drone",
            "TRACK":  "NANOTRACK LOCKED  — tracking target",
            "COAST":  "NANOTRACK COASTING — target occluded",
            "STANDBY": "STANDBY           — detection/tracking OFF",
        }
        print(f"[ALGO]  {ts}  {labels.get(algo_id, algo_id)} {extra}")

    def current(self):
        return self._last or "UNKNOWN"


def _hud_label(algo_id):
    return {
        "SEARCH": "SCANNING",
        "TRACK":  "TRACK",
        "COAST":  "COASTING",
        "STANDBY": "STANDBY",
    }.get(algo_id, algo_id)


def warmup_npu(detector, tries=3):
    """
    Force QNN/HTP device creation with a dummy inference BEFORE the camera
    opens, so the DSP fastrpc transport wins the render/DMA resources.
    Returns True if the NPU produced valid output.
    """
    print("[MAIN] warming up NPU before camera…")
    dummy = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
    for i in range(tries):
        try:
            detector.run(dummy)
            if getattr(detector, "npu_ok", False):
                print(f"[MAIN] NPU warm-up OK (attempt {i + 1}).")
                return True
        except Exception as e:
            print(f"[MAIN] NPU warm-up attempt {i + 1} failed: {e}")
        time.sleep(0.4)
    print("[MAIN] NPU warm-up FAILED — DSP likely wedged.")
    print("[MAIN] Run:  ./npu_recover.sh   then relaunch.")
    return False


# ─────────────────────────────────────────────────────────────────────────────
#  DETECTION HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def _best_detection(dets, min_conf):
    """
    dets: output of Detector.run() — a list of flat tuples
    (x1, y1, x2, y2, score, cls_id), per detection.py's docstring:
        run(frame) -> [(x1, y1, x2, y2, score, cls_id), ...]
    Also tolerates dict-style records ({'box':..., 'score':...}) or
    nested (box_tuple, score, cls) records defensively.
    Returns the highest-confidence detection's box (x1,y1,x2,y2) or None.
    """
    best_box   = None
    best_score = -1.0
    for d in dets or []:
        if isinstance(d, dict):
            box   = d.get("box")
            score = d.get("score", 0.0)
        elif len(d) >= 5 and not hasattr(d[0], "__len__"):
            # flat (x1, y1, x2, y2, score, cls_id) — Detector.run()'s format
            box   = (d[0], d[1], d[2], d[3])
            score = d[4]
        else:
            # nested (box, score, cls) or (box, score)
            box   = d[0]
            score = d[1] if len(d) > 1 else 0.0
        if box is None or score < min_conf:
            continue
        if score > best_score:
            best_score = score
            best_box   = box
    return best_box, (best_score if best_box is not None else 0.0)


def _expand_roi(box, fw, fh, factor=ROI_EXPAND_FACTOR):
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
    nw, nh = w * factor, h * factor
    rx1 = max(0, int(cx - nw / 2))
    ry1 = max(0, int(cy - nh / 2))
    rx2 = min(fw, int(cx + nw / 2))
    ry2 = min(fh, int(cy + nh / 2))
    return rx1, ry1, rx2, ry2


def yolo_detect(detector, frame, min_conf=SCAN_CONF, roi=None):
    """
    Runs the NPU detector, either on the full frame or a cropped ROI
    (roi = (x1,y1,x2,y2) in frame coords). Returns box in FULL FRAME
    coords, or None.
    """
    if roi is not None:
        rx1, ry1, rx2, ry2 = roi
        if rx2 - rx1 < 4 or ry2 - ry1 < 4:
            roi = None

    if roi is not None:
        rx1, ry1, rx2, ry2 = roi
        crop = frame[ry1:ry2, rx1:rx2]
        if crop.size == 0:
            crop = frame
            rx1 = ry1 = 0
        dets = detector.run(crop)
        box, score = _best_detection(dets, min_conf)
        if box is None:
            return None, 0.0
        x1, y1, x2, y2 = box
        return (x1 + rx1, y1 + ry1, x2 + rx1, y2 + ry1), score

    dets = detector.run(frame)
    return _best_detection(dets, min_conf)


# ─────────────────────────────────────────────────────────────────────────────
#  SELECTION HELPER  (Flask tap/drag -> xyxy box)
# ─────────────────────────────────────────────────────────────────────────────

def _selection_to_box(manual_sel, fw, fh):
    """
    Convert a Flask selection dict to an (x1,y1,x2,y2) tuple,
    or None if the box is too small to be useful.
    """
    MIN = 4
    if manual_sel["type"] == "drag":
        x1 = max(0, int(manual_sel["x1"]))
        y1 = max(0, int(manual_sel["y1"]))
        x2 = min(fw, int(manual_sel["x2"]))
        y2 = min(fh, int(manual_sel["y2"]))
        if x2 - x1 < MIN or y2 - y1 < MIN:
            return None
        return (x1, y1, x2, y2)
    else:  # click
        cx, cy = int(manual_sel["x"]), int(manual_sel["y"])
        if ENABLE_REID_EXTRAS:
            return auto_bbox(None, cx, cy)   # auto_bbox doesn't need frame here
        size = 60
        x1 = max(0, cx - size // 2)
        y1 = max(0, cy - size // 2)
        x2 = min(fw, cx + size // 2)
        y2 = min(fh, cy + size // 2)
        return (x1, y1, x2, y2)


# ─────────────────────────────────────────────────────────────────────────────
#  MAIN LOOP
# ─────────────────────────────────────────────────────────────────────────────

def main(detector=None, blackbox=None):
    if detector is None:
        detector = Detector()

    # ── NPU WARM-UP — must happen BEFORE open_source() / libcamera ───────────
    if not warmup_npu(detector):
        raise RuntimeError("NPU unavailable at startup (run ./npu_recover.sh)")

    # ── Tracker ───────────────────────────────────────────────────────────────
    tracker = NanoTracker()
    print("[MAIN] backend = phase1_qnn.bin (NPU/YOLO detect) + NanoTrack (track)")
    print(f"[MAIN] YOLO re-verify every {YOLO_VERIFY_EVERY} frames while locked")
    print("[MAIN] auto-lock ON — YOLO scans full frame until a target is found")

    # ── Optional ReID (ENABLE_REID_EXTRAS) ───────────────────────────────────
    reid_enc  = ReIDEncoder()           if ENABLE_REID_EXTRAS else None
    tmpl_bank = TemplateBank(reid_enc)  if ENABLE_REID_EXTRAS else None
    vel_track = VelocityTracker()       if ENABLE_REID_EXTRAS else None
    prev_box  = None
    seed_area = None

    # ── Support ───────────────────────────────────────────────────────────────
    fps_c    = FPSCounter()
    if blackbox is None:
        blackbox = BlackBox()
    flog     = FlightLogger()
    algo_log = AlgoLogger()
    frame_n  = 0
    frames_since_lock = 0   # counts frames since last YOLO (re-)seed

    sender = None
    if HAVE_SENDER:
        try:
            sender = CommandSender(verbose=False)
        except Exception as e:
            print(f"[MAIN] CommandSender init failed ({e})")

    # ── Flask MJPEG stream ────────────────────────────────────────────────────
    frame_buf = FrameBuffer()
    sel_queue = SelectionQueue()
    rot_state = start_flask(frame_buf, sel_queue, host=FLASK_HOST, port=FLASK_PORT)

    # ── Camera opens AFTER NPU session is established ─────────────────────────
    cap, source_label, is_file = open_source()
    cam = CameraThread(cap, is_file=is_file)
    time.sleep(0.3)
    print(f"[MAIN] Source: {source_label}")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) if is_file else 0
    video_fps    = cap.get(cv2.CAP_PROP_FPS)             if is_file else 30
    if video_fps <= 0:
        video_fps = 30

    print("[MAIN] HEADLESS — no display window, streaming via Flask")

    while True:
        ok, frame = cam.read()
        if not ok or frame is None:
            if is_file and cam.is_eof():
                cam.reset_video()
            time.sleep(0.005)
            continue

        # ── Apply CW/CCW rotation from the Flask page buttons ────────────────
        # A 90°/270° rotation swaps width/height, so aim_x/aim_y (the
        # crosshair / dead-center reference used for dx,dy) are derived
        # fresh from the *rotated* frame's shape every frame rather than
        # from the fixed WIDTH/HEIGHT constants.
        frame = apply_rotation(frame, rot_state.get())

        if is_file:
            frame_n = max(0, int(cam.current_pos()))
        else:
            frame_n += 1

        fh, fw = frame.shape[:2]
        aim_x, aim_y = fw // 2, fh // 2

        # ══════════════════════════════════════════════════════════════════════
        #  CH8 STATE — decide whether detection/tracking runs at all.
        #    STANDBY (CH8 < TRACK_LOW): tracker OFF, no bbox, no NPU.
        #    Otherwise: normal pipeline (SEARCHING / ENGAGED).
        # ══════════════════════════════════════════════════════════════════════
        tracking_on = (sender is None) or sender.is_tracking_enabled()

        # ══════════════════════════════════════════════════════════════════════
        #  MANUAL OVERRIDE — Flask tap/drag re-seeds NanoTrack to a specific
        #  detection.  Always takes priority over auto-lock.
        #  Ignored in STANDBY (tracking off).
        # ══════════════════════════════════════════════════════════════════════
        manual_sel = sel_queue.pop()
        if manual_sel is not None and tracking_on:
            sel_box = _selection_to_box(manual_sel, fw, fh)
            if sel_box is not None:
                print(f"[MAIN] manual select -> box={sel_box}")
                tracker.init(frame, sel_box)
                if tracker.state == tracker.LOCKED:
                    algo_log.log("TRACK", f"(manual select @ {frame_n})")
                    frames_since_lock = 0
                    if ENABLE_REID_EXTRAS:
                        x1, y1, x2, y2 = sel_box
                        tmpl_bank.reset()
                        vel_track.reset()
                        seed_area = (x2 - x1) * (y2 - y1)
                        prev_box  = None

        # ══════════════════════════════════════════════════════════════════════
        #  STATE-DRIVEN PIPELINE
        #    STANDBY            -> tracker.reset(): drop lock, skip detection
        #    SCANNING           -> YOLO runs full-frame every frame
        #    LOCKED / COASTING  -> NanoTrack runs every frame;
        #                          YOLO re-verifies every YOLO_VERIFY_EVERY
        #                          frames on an ROI crop around the box.
        #    coast exceeded     -> NanoTracker.reset() already fired inside
        #                          update(); state falls back to SCANNING,
        #                          so YOLO restarts full-frame next loop.
        # ══════════════════════════════════════════════════════════════════════
        if not tracking_on:
            # ── STANDBY: strictly no detection, no tracking, no bbox ─────────
            if tracker.state != tracker.SCANNING:
                tracker.reset()          # drop any existing lock
            out = {"box": None, "center": (aim_x, aim_y), "state": "SCANNING"}
            algo_log.log("STANDBY")
            frames_since_lock = 0

        elif tracker.state == tracker.SCANNING:
            box, score = yolo_detect(detector, frame, min_conf=SCAN_CONF, roi=None)
            if box is not None:
                tracker.init(frame, box)
                if tracker.state == tracker.LOCKED:
                    algo_log.log("TRACK", f"(auto-lock @ {frame_n}, conf={score:.2f})")
                    frames_since_lock = 0
                    if ENABLE_REID_EXTRAS:
                        x1, y1, x2, y2 = box
                        tmpl_bank.reset()
                        vel_track.reset()
                        seed_area = (x2 - x1) * (y2 - y1)
                        prev_box  = None
            out = tracker.update(frame)  # no-op while SCANNING, returns empty

        else:
            out = tracker.update(frame)
            frames_since_lock += 1

            # ── periodic YOLO re-verify / re-seed (drift correction) ─────────
            if (tracker.state in (tracker.LOCKED, tracker.COASTING)
                    and frames_since_lock % YOLO_VERIFY_EVERY == 0
                    and tracker.box is not None):
                roi = _expand_roi(tracker.box, fw, fh)
                vbox, vscore = yolo_detect(detector, frame, min_conf=SCAN_CONF, roi=roi)
                if vbox is not None:
                    tracker.init(frame, vbox)
                    print(f"[MAIN] YOLO re-verify OK @ {frame_n} "
                          f"conf={vscore:.2f} box={vbox}")
                    if ENABLE_REID_EXTRAS:
                        x1, y1, x2, y2 = vbox
                        seed_area = (x2 - x1) * (y2 - y1)
                else:
                    print(f"[MAIN] YOLO re-verify MISS @ {frame_n} "
                          f"(keeping NanoTrack result)")

            # ── if NanoTracker fell back to SCANNING (coast exceeded) ────────
            if tracker.state == tracker.SCANNING:
                algo_log.log("SEARCH", f"(target lost @ {frame_n} — YOLO restarting)")
                frames_since_lock = 0

        # ── Sync algo_log with tracker state (skip while STANDBY) ────────────
        if tracking_on:
            if tracker.state == tracker.SCANNING:
                algo_log.log("SEARCH")
            elif tracker.state == tracker.LOCKED:
                algo_log.log("TRACK")
            elif tracker.state == tracker.COASTING:
                algo_log.log("COAST")

        # ── Optional ReID extras while tracking ──────────────────────────────
        if (tracking_on and ENABLE_REID_EXTRAS
                and tracker.state == tracker.LOCKED and out.get("box") is not None):
            box = out["box"]
            vel_track.update(box)

            if seed_area and seed_area > 0:
                curr_area = (box[2] - box[0]) * (box[3] - box[1])
                ratio     = curr_area / seed_area
                if ratio > 1.8 or ratio < 1 / 1.8:
                    print(f"[REID] scale drift ratio={ratio:.2f} — reseeding")
                    tracker.init(frame, box)
                    seed_area = curr_area

            if frame_n % 15 == 0:
                tmpl_bank.try_save(frame, box, prev_box)
            if frame_n % 20 == 0 and tmpl_bank.count > 0:
                same, score = tmpl_bank.verify(frame, box)
                if not same:
                    print(f"[REID] target mismatch (score={score:.2f}) — "
                          f"keeping NanoTrack result, not auto-dropping")
            prev_box = box

        # ── Derive HUD data ───────────────────────────────────────────────────
        box      = out.get("box")
        delta    = (0, 0)
        box_area = 0

        if box is not None and tracker.is_locked and tracking_on:
            cx, cy   = out["center"]
            delta    = (cx - aim_x, cy - aim_y)
            box_area = (box[2] - box[0]) * (box[3] - box[1])

        fps_c.tick()
        fps      = fps_c.fps()
        dx, dy   = delta
        algo_tag = algo_log.current()

        # ── FC / drone output ─────────────────────────────────────────────────
        fc_state = {}
        follow   = False
        throttle = 1000

        if sender is not None:
            locked_now = tracker.is_locked and box is not None and tracking_on
            direction  = "ON" if locked_now else "LOST"
            sender.send_direction(direction, locked_now, dx, dy, box_area)
            fc_state = sender.get_fc_state()
            follow   = sender.is_follow_active()
            throttle = sender.get_throttle()

        attitude = None
        if fc_state:
            attitude = {
                "yaw":   fc_state.get("yaw",   0.0),
                "pitch": fc_state.get("pitch", 0.0),
                "roll":  fc_state.get("roll",  0.0),
            }

        flog.tick(
            fps=fps, locked=(tracker.is_locked and tracking_on),
            direction=("ON TARGET" if (box is not None and tracking_on) else "LOST"),
            dx=dx, dy=dy, tracker=out["state"], box_area=box_area,
            fc_state=fc_state, follow=follow, throttle=throttle,
        )

        # ── Build HUD frame ───────────────────────────────────────────────────
        display = frame.copy()
        if box is not None and tracking_on:
            display = draw_zoom_inset(display, box)

        hud_lock = tracker.is_locked and tracking_on
        display = draw_hud(display, {
            "aim":           (aim_x, aim_y),
            "detections":    [],            # NanoTrack owns tracking internally
            "fps":           fps,
            "lock_active":   hud_lock,
            "mode":          sender.get_mode() if sender is not None else "STANDBY",
            "predicted_box": box if (tracking_on and tracker.state == tracker.COASTING) else None,
            "matched_box":   box if (tracking_on and tracker.state == tracker.LOCKED)   else None,
            "delta":         delta,
            "tracker":       tracker,
            "attitude":      attitude,
            "source_label":  (
                f"{source_label} [{out['state']}]"
                f"[{_hud_label(algo_tag)}]"
            ),
        })
        display = draw_timeline(
            display,
            frame_number=frame_n,
            total_frames=total_frames,
            fps=video_fps,
            visible=is_file and total_frames > 0,
        )

        # ── BlackBox: display -> tracking/; raw frame -> raw/ ─────────────────
        blackbox.write(display, raw=frame, overlay_data={
            "armed":  fc_state.get("armed",   False),
            "follow": follow,
            "locked": (tracker.is_locked and tracking_on),
            "tracker": out["state"],
            "volt":   fc_state.get("voltage", 0.0),
            "ch3":    throttle,
            "motors": fc_state.get("motors",  [0, 0, 0, 0]),
            "roll":   fc_state.get("roll",    0.0),
            "pitch":  fc_state.get("pitch",   0.0),
            "yaw":    fc_state.get("yaw",     0.0),
            "dx":  dx,  "dy": dy,
            "fps": fps, "area": box_area,
            "algo": algo_tag,
        })

        if ENABLE_FLASK_STREAM:
            frame_buf.push(display)


# ─────────────────────────────────────────────────────────────────────────────
#  ENTRY POINT
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    detector = None
    blackbox = None
    try:
        detector = Detector()
        blackbox = BlackBox()
        main(detector=detector, blackbox=blackbox)
    except KeyboardInterrupt:
        print("\n[MAIN] Ctrl-C — shutting down")
    except Exception:
        traceback.print_exc()
        try:
            with open("crash_log.txt", "w") as f:
                traceback.print_exc(file=f)
        except Exception:
            pass
    finally:
        if blackbox is not None:
            try:
                blackbox.close()
            except Exception:
                pass
        if detector is not None:
            try:
                detector.close()
                print("[MAIN] NPU session released cleanly.")
            except Exception:
                pass
        sys.exit(0)

"""
main.py  —  Drone Aim Tracker  (NanoTrack + Re-ID + 4 fixes wired in)
======================================================================
Fix 1: try_save() at seed time — quality filter on first template
Fix 2: periodic_reseed() every RESEED_EVERY frames — prevents drift
Fix 4: velocity_correct inside nanotrack.py — wired via prev_box tracking
Fix 5: scale_drifted() check every frame while NANO LIVE — re-seeds on zoom

Algorithm flow:

  [SEEDING] YOLO+EMA finding first lock
       ↓ seed NanoTrack + try_save first template
  [NANO LIVE]
       ↓ every TEMPLATE_SAVE_N frames  → try_save (Fix 1 quality filter)
       ↓ every RESEED_EVERY frames     → periodic_reseed if Re-ID ok (Fix 2)
       ↓ every frame                   → scale_drifted check (Fix 5)
       ↓ every YOLO_ROI_CHECK_N frames → YOLO ROI scan
            Correct target in ROI?
              YES → continue NanoTrack
              NO  → YOLO full frame scan
                      Drone found elsewhere?
                        YES → retarget → re-seed NanoTrack
                        NO  → Re-ID verify (template bank)
                                Same drone? YES → continue
                                Same drone? NO  → Kalman hold
  [KALMAN HOLD]
       ↓ YOLO finds something → Re-ID verify → retarget or stay

Terminal log (prints on state change only):
  [ALGO] SEEDING
  [ALGO] NANOTRACK LIVE
  [ALGO] YOLO ROI CHECK
  [ALGO] YOLO FULL SCAN
  [ALGO] REID VERIFY
  [ALGO] KALMAN HOLD
"""

import sys
import time
import traceback

import cv2
import numpy as np

from config import (
    WIDTH, HEIGHT, HEADLESS, ENABLE_DRONE, TRACKER_MODE,
    MAX_COAST_FRAMES,
    YOLO_ROI_CHECK_N, TEMPLATE_SAVE_N,
    ROI_EXPAND_FACTOR,
    RESEED_EVERY,       # Fix 2
)
from camera import open_source, CameraThread
from detection import Detector, CLASSES
from tracking.tracker import Tracker
from tracking.nanotrack import NanoTracker
from tracking.kalman import KalmanTracker
from tracking.reid import ReIDEncoder
from tracking.template_bank import TemplateBank
from gui import draw_hud, draw_zoom_inset
from drone.blackbox import BlackBox
from drone.flight_logger import FlightLogger

HAVE_SENDER = False
if ENABLE_DRONE:
    try:
        from drone.command_sender import CommandSender
        HAVE_SENDER = True
    except Exception as e:
        print(f"[MAIN] command_sender unavailable ({e}) — vision-only mode")


class FPSCounter:
    def __init__(self, avg_over=30):
        self.ts = []; self.avg_over = avg_over
    def tick(self):
        self.ts.append(time.perf_counter())
        if len(self.ts) > self.avg_over: self.ts.pop(0)
    def fps(self):
        if len(self.ts) < 2: return 0.0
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
            "SEEDING":    "YOLO+EMA SEEDING    — finding drone for first lock",
            "NANO":       "NANOTRACK LIVE      — YOLO completely OFF",
            "ROI_CHECK":  "YOLO ROI CHECK      — scanning bbox region only",
            "FULL_SCAN":  "YOLO FULL SCAN      — drone not in ROI, full search",
            "REID":       "RE-ID VERIFY        — template similarity check",
            "KALMAN":     "KALMAN HOLD         — wrong object, holding position",
            "EMA":        "EMA ACTIVE          — YOLO+EMA full pipeline",
        }
        print(f"[ALGO]  {ts}  {labels.get(algo_id, algo_id)} {extra}")
    def current(self):
        return self._last or "UNKNOWN"


def _hud_label(algo_id):
    return {
        "SEEDING":   "YOLO+EMA",
        "NANO":      "NANOTRACK",
        "ROI_CHECK": "ROI CHECK",
        "FULL_SCAN": "FULL SCAN",
        "REID":      "RE-ID",
        "KALMAN":    "KALMAN",
        "EMA":       "EMA",
    }.get(algo_id, algo_id)


def _roi_crop(frame, box_xyxy, expand=1.5):
    """Expand bbox by factor and clamp to frame. Returns (crop, offset_x, offset_y)"""
    fh, fw = frame.shape[:2]
    x1, y1, x2, y2 = box_xyxy
    cx, cy = (x1+x2)/2, (y1+y2)/2
    hw = (x2-x1)/2 * expand
    hh = (y2-y1)/2 * expand
    rx1 = max(0,  int(cx - hw))
    ry1 = max(0,  int(cy - hh))
    rx2 = min(fw, int(cx + hw))
    ry2 = min(fh, int(cy + hh))
    return frame[ry1:ry2, rx1:rx2], rx1, ry1


def _detections_in_roi(detector, frame, box_xyxy, expand, fw, fh):
    """
    Run YOLO on the expanded ROI crop only.
    Returns detections translated back to full-frame coordinates.
    """
    crop, ox, oy = _roi_crop(frame, box_xyxy, expand)
    if crop.size == 0:
        return []
    dets = detector.run(crop)
    translated = []
    for d in dets:
        translated.append((
            d[0]+ox, d[1]+oy, d[2]+ox, d[3]+oy, d[4], d[5]
        ))
    return translated


def main():
    WINDOW = "Drone Tracker"
    if not HEADLESS:
        cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(WINDOW, WIDTH, HEIGHT)
    else:
        print("[MAIN] HEADLESS — Ctrl-C=quit")

    detector = Detector()
    fps_c    = FPSCounter()
    blackbox = BlackBox()
    flog     = FlightLogger()
    algo_log = AlgoLogger()
    frame_n  = 0

    USE_NANO = (TRACKER_MODE == "nano")

    if USE_NANO:
        nano        = NanoTracker()
        ema_tracker = Tracker()
        kalman      = KalmanTracker()
        reid_enc    = ReIDEncoder()
        bank        = TemplateBank(reid_enc)

        # ── tier states ──
        # "SEEDING"   — YOLO+EMA finding first lock to seed NanoTrack
        # "NANO"      — NanoTrack live, YOLO off
        # "FULL_SCAN" — YOLO full frame scan after ROI failed
        # "REID"      — Re-ID verify after full scan also failed
        # "KALMAN"    — Kalman hold, wrong object confirmed
        tier = "SEEDING"

        # Fix 2 — track previous box for try_save() stability check
        _prev_nano_box = None

        print("[MAIN] TRACKER_MODE=nano  |  NanoTrack + Re-ID + Fixes 1,2,4,5")
        print(f"[MAIN] ROI check every {YOLO_ROI_CHECK_N} frames  "
              f"| Template save every {TEMPLATE_SAVE_N} frames  "
              f"| Re-seed every {RESEED_EVERY} frames")
    else:
        tracker = Tracker()
        print("[MAIN] TRACKER_MODE=ema")

    sender = None
    if HAVE_SENDER:
        try:
            sender = CommandSender(verbose=False)
            print("[MAIN] CommandSender active")
        except Exception as e:
            print(f"[MAIN] CommandSender init failed ({e})")

    cap, source_label, is_file = open_source()
    cam = CameraThread(cap, is_file=is_file)
    time.sleep(0.3)

    if not HEADLESS:
        print("\nR=reset  V=video  C=cam  Q=quit\n")

    detections = []

    while True:
        ok, frame = cam.read()
        if not ok or frame is None:
            if is_file and cam.is_eof():
                cam.reset_video()
            time.sleep(0.005)
            continue

        frame_n += 1
        fh, fw = frame.shape[:2]
        aim_x, aim_y = fw // 2, fh // 2

        # ══════════════════════════════════════════════════════════════════════
        #  YOUR ALGORITHM — NANO MODE
        # ══════════════════════════════════════════════════════════════════════
        if USE_NANO:

            # ── TIER 0: SEEDING — YOLO+EMA finding first lock ─────────────────
            if tier == "SEEDING":
                algo_log.log("SEEDING")
                detections  = detector.run(frame)
                ema_out     = ema_tracker.update(detections)
                out         = ema_out

                if ema_tracker.is_locked and ema_out["box"] is not None:
                    nano.init(frame, ema_out["box"])
                    if nano.state == NanoTracker.LOCKED:
                        bank.reset()
                        # Fix 1: use try_save() at seed time (quality filter)
                        saved = bank.try_save(frame, ema_out["box"], prev_box=None)
                        if not saved:
                            # fallback: raw save if quality check fails at seed
                            bank.save(frame, ema_out["box"])
                        kalman.init(ema_out["box"])
                        _prev_nano_box = ema_out["box"]
                        tier = "NANO"
                        ema_tracker.reset()
                        detections = []
                        algo_log.log("NANO", f"(seeded @ frame {frame_n})")
                        out = nano.update(frame)
                    else:
                        print(f"[NANO] init failed @ frame {frame_n}")

                active_tracker = ema_tracker

            # ── TIER 1: NANO LIVE ─────────────────────────────────────────────
            elif tier == "NANO":
                algo_log.log("NANO")
                detections = []
                out = nano.update(frame)

                if out["box"] is not None:
                    kalman.update(out["box"])

                    # ── Fix 5: scale drift check every frame ──────────────────
                    if nano.scale_drifted(out["box"]):
                        print(f"[FIX5] scale drift → re-seeding @ frame {frame_n}")
                        nano.periodic_reseed(frame)
                        # update seed ref via periodic_reseed (already done inside)

                    # ── Fix 1: quality-filtered template save ─────────────────
                    if frame_n % TEMPLATE_SAVE_N == 0:
                        bank.try_save(frame, out["box"], prev_box=_prev_nano_box)

                    # ── Fix 2: periodic re-seed if Re-ID confirms same target ──
                    if frame_n % RESEED_EVERY == 0 and bank.has_templates:
                        is_same, score = bank.verify(frame, out["box"])
                        if is_same:
                            ok_reseed = nano.periodic_reseed(frame)
                            if ok_reseed:
                                algo_log.log("NANO",
                                    f"(re-seeded @ frame {frame_n}"
                                    f" Re-ID={score:.2f})")
                                algo_log._last = "NANO"
                        else:
                            # Re-ID disagrees at reseed time → Kalman
                            tier = "KALMAN"
                            nano.reset()
                            algo_log.log("KALMAN",
                                f"(Re-ID failed at reseed score={score:.2f})")

                    # ── ROI YOLO check every N frames ─────────────────────────
                    if tier == "NANO" and frame_n % YOLO_ROI_CHECK_N == 0:
                        algo_log.log("ROI_CHECK")
                        roi_dets = _detections_in_roi(
                            detector, frame, out["box"],
                            ROI_EXPAND_FACTOR, fw, fh
                        )
                        detections = roi_dets

                        if not roi_dets:
                            algo_log.log("FULL_SCAN")
                            full_dets = detector.run(frame)
                            detections = full_dets

                            if full_dets:
                                # drone found somewhere else — retarget
                                best_det = max(full_dets, key=lambda d: d[4])
                                nano.init(frame, best_det[:4])
                                if nano.state == NanoTracker.LOCKED:
                                    bank.reset()
                                    # Fix 1: quality-filtered save on retarget
                                    saved = bank.try_save(
                                        frame, best_det[:4], prev_box=None)
                                    if not saved:
                                        bank.save(frame, best_det[:4])
                                    kalman.init(best_det[:4])
                                    _prev_nano_box = tuple(best_det[:4])
                                    tier = "NANO"
                                    algo_log.log("NANO",
                                        f"(retargeted @ frame {frame_n})")
                                    out = nano.update(frame)
                            else:
                                # nothing anywhere — Re-ID verify
                                algo_log.log("REID")
                                is_same, score = bank.verify(frame, out["box"])
                                if is_same:
                                    algo_log.log("NANO",
                                        f"(Re-ID ok {score:.2f})")
                                else:
                                    tier = "KALMAN"
                                    nano.reset()
                                    algo_log.log("KALMAN")

                        if tier == "NANO":
                            algo_log._last = "NANO"

                    # ── update prev box for next try_save ─────────────────────
                    _prev_nano_box = out["box"]

                elif nano.is_lost:
                    # NanoTrack coasted out naturally
                    tier = "SEEDING"
                    bank.reset()
                    ema_tracker.reset()
                    _prev_nano_box = None
                    algo_log.log("SEEDING")
                    detections  = detector.run(frame)
                    ema_out     = ema_tracker.update(detections)
                    out         = ema_out

                active_tracker = nano

            # ── TIER 2: KALMAN HOLD ───────────────────────────────────────────
            elif tier == "KALMAN":
                algo_log.log("KALMAN")
                detections = detector.run(frame)

                if detections:
                    best_det  = max(detections, key=lambda d: d[4])
                    is_same, score = bank.verify(frame, best_det[:4])
                    if is_same:
                        nano.init(frame, best_det[:4])
                        if nano.state == NanoTracker.LOCKED:
                            # Fix 1: quality-filtered save on recovery
                            saved = bank.try_save(
                                frame, best_det[:4], prev_box=None)
                            if not saved:
                                bank.save(frame, best_det[:4])
                            kalman.init(best_det[:4])
                            _prev_nano_box = tuple(best_det[:4])
                            tier = "NANO"
                            algo_log.log("NANO",
                                f"(recovered @ frame {frame_n}"
                                f" Re-ID={score:.2f})")
                            out = nano.update(frame)
                            detections = []
                        else:
                            out = {"state": "COASTING", "box": kalman.predict(),
                                   "center": None, "score": 0.0}
                    else:
                        kb = kalman.predict()
                        if kb is not None:
                            b = tuple(int(v) for v in kb)
                            out = {"state": "COASTING", "box": b,
                                "center": ((b[0]+b[2])//2, (b[1]+b[3])//2),
                                "score": 0.0}
                        else:
                            out = {"state": "SCANNING", "box": None,
                                "center": None, "score": 0.0}
                else:
                    kb = kalman.predict()
                    if kb is not None:
                        b = tuple(int(v) for v in kb)
                        out = {"state": "COASTING", "box": b,
                               "center": ((b[0]+b[2])//2, (b[1]+b[3])//2),
                               "score": 0.0}
                    else:
                        out = {"state": "SCANNING", "box": None,
                               "center": None, "score": 0.0}

                active_tracker = nano

        # ══════════════════════════════════════════════════════════════════════
        #  EMA MODE — original unchanged
        # ══════════════════════════════════════════════════════════════════════
        else:
            algo_log.log("EMA")
            detections = detector.run(frame)
            out        = tracker.update(detections)
            active_tracker = tracker

        # ── fix center if missing ─────────────────────────────────────────────
        if out.get("box") is not None and out.get("center") is None:
            b = out["box"]
            out["center"] = ((b[0]+b[2])//2, (b[1]+b[3])//2)

        # ── unified output ────────────────────────────────────────────────────
        box      = out["box"]
        state    = out["state"]
        delta    = (0, 0)
        box_area = 0
        if box is not None and active_tracker.is_locked:
            cx, cy   = out["center"]
            delta    = (cx - aim_x, cy - aim_y)
            box_area = (box[2]-box[0]) * (box[3]-box[1])

        fps_c.tick(); fps = fps_c.fps()
        dx, dy   = delta
        algo_tag = algo_log.current()

        # ── command sender ────────────────────────────────────────────────────
        fc_state = {}; follow = False; throttle = 1000
        if sender is not None:
            direction = "ON" if active_tracker.is_locked and box is not None else "LOST"
            sender.send_direction(direction, active_tracker.is_locked,
                                  dx, dy, box_area)
            fc_state = sender.get_fc_state()
            follow   = sender.is_follow_active()
            throttle = sender.get_throttle()

        attitude = None
        if fc_state:
            attitude = {'yaw':   fc_state.get('yaw',   0.0),
                        'pitch': fc_state.get('pitch', 0.0),
                        'roll':  fc_state.get('roll',  0.0)}

        # ── recording ─────────────────────────────────────────────────────────
        blackbox.write(frame, {
            "armed":  fc_state.get("armed", False), "follow": follow,
            "locked": active_tracker.is_locked,     "tracker": state,
            "volt":   fc_state.get("voltage", 0.0), "ch3": throttle,
            "motors": fc_state.get("motors", [0,0,0,0]),
            "roll":   fc_state.get("roll",  0.0),
            "pitch":  fc_state.get("pitch", 0.0),
            "yaw":    fc_state.get("yaw",   0.0),
            "dx": dx, "dy": dy, "fps": fps, "area": box_area,
            "algo": algo_tag,
            "templates": bank.template_count if USE_NANO else 0,
        })
        flog.tick(fps=fps, locked=active_tracker.is_locked,
                  direction=("ON TARGET" if box is not None else "LOST"),
                  dx=dx, dy=dy, tracker=state, box_area=box_area,
                  fc_state=fc_state, follow=follow, throttle=throttle)

        # ── HUD ───────────────────────────────────────────────────────────────
        key = 255
        if not HEADLESS:
            display = frame.copy()
            if box is not None:
                display = draw_zoom_inset(display, box)

            locked_state    = active_tracker.LOCKED
            coasting_state  = active_tracker.COASTING
            verifying_state = getattr(active_tracker, 'VERIFYING', None)

            tmpl_str = (f" T:{bank.template_count}"
                        if USE_NANO and bank.has_templates else "")

            display = draw_hud(display, {
                'aim':           (aim_x, aim_y),
                'detections':    detections,
                'fps':           fps,
                'lock_active':   active_tracker.is_locked,
                'predicted_box': box if state == coasting_state   else None,
                'matched_box':   box if state in (locked_state,
                                                  verifying_state) else None,
                'delta':         delta,
                'tracker':       active_tracker,
                'attitude':      attitude,
                'source_label':  (f"{source_label} [{state}]"
                                  f"[{_hud_label(algo_tag)}]{tmpl_str}"),
            })
            cv2.imshow(WINDOW, display)
            key = cv2.waitKey(1) & 0xFF

        # ── keys ──────────────────────────────────────────────────────────────
        if key == ord('q'):
            break
        elif key == ord('r'):
            if USE_NANO:
                nano.reset(); ema_tracker.reset()
                kalman.reset(); bank.reset()
                _prev_nano_box = None
                tier = "SEEDING"
            else:
                tracker.reset()
            print("[MAIN] Reset")
        elif key == ord('v'):
            try:
                cam.release()
                cap, source_label, is_file = open_source("browse")
                cam = CameraThread(cap, is_file=is_file)
                time.sleep(0.3)
                if USE_NANO:
                    nano.reset(); ema_tracker.reset()
                    kalman.reset(); bank.reset()
                    _prev_nano_box = None
                    tier = "SEEDING"
                else:
                    tracker.reset()
            except Exception as e:
                print(f"[MAIN] video open failed: {e}")
        elif key == ord('c'):
            try:
                cam.release()
                cap, source_label, is_file = open_source()
                cam = CameraThread(cap, is_file=is_file)
                time.sleep(0.3)
                if USE_NANO:
                    nano.reset(); ema_tracker.reset()
                    kalman.reset(); bank.reset()
                    _prev_nano_box = None
                    tier = "SEEDING"
                else:
                    tracker.reset()
            except Exception as e:
                print(f"[MAIN] cam open failed: {e}")

    cam.release(); blackbox.stop(); flog.close()
    if sender is not None: sender.close()
    if not HEADLESS: cv2.destroyAllWindows()
    print("[MAIN] Clean exit")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n[MAIN] Ctrl-C — shutting down")
    except Exception:
        traceback.print_exc()
        try:
            with open("crash_log.txt", "w") as f:
                traceback.print_exc(file=f)
        except Exception:
            pass
        sys.exit(1)
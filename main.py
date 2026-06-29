"""
main.py  —  Drone Aim Tracker
==============================
B&W mask used ONLY in two cases:
  1. YOLO ROI fails during normal tracking → B&W verify before full scan
  2. High motion detected → B&W verify (YOLO gated)

No Kalman. No Re-ID in decision. Simple and clean.

Flow:

  DETECT phase (YOLO only, no B&W):
    YOLO full scan every frame → EMA confirms → seed NanoTrack

  NANO phase (NanoTrack drives):
    Every YOLO_ROI_CHECK_N frames:
      YOLO ROI check
        found → continue
        fail  → B&W verify  ← condition 1
                  blob ok → continue
                  no blob → YOLO full scan
                              found → reseed NanoTrack
                              not found → back to DETECT

    High motion detected:
      YOLO gated OFF
      B&W verify every BW_MOTION_CHECK_N frames  ← condition 2
        blob ok → continue
        no blob → YOLO full scan → reseed or continue

Keys: R=reset  V=video  C=cam  Q=quit
"""

import sys
import time
import traceback

import cv2
import numpy as np

from config import (
    WIDTH, HEIGHT, HEADLESS, ENABLE_DRONE, TRACKER_MODE,
    YOLO_VERIFY_EVERY as YOLO_ROI_CHECK_N,
    TEMPLATE_SAVE_N, ROI_EXPAND_FACTOR, RESEED_EVERY,
    VEL_HIGH_THRESHOLD,
    MOTION_DIFF_THRESHOLD, BLUR_SHARP_THRESHOLD, MOTION_SUPPRESS_FRAMES,
    BW_MOTION_CHECK_N,
)
from camera import open_source, CameraThread
from detection import Detector, CLASSES
from tracking.tracker import Tracker
from tracking.nanotrack import NanoTracker
from tracking.reid import ReIDEncoder
from tracking.template_bank import TemplateBank
from tracking.bw_mask import BWMaskVerifier
from gui import draw_hud, draw_zoom_inset, draw_timeline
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
        return (len(self.ts)-1)/el if el > 0 else 0.0


class AlgoLogger:
    def __init__(self):
        self._last = None
    def log(self, algo_id, extra=""):
        if algo_id == self._last: return
        self._last = algo_id
        ts = time.strftime("%H:%M:%S")
        labels = {
            "DETECT":    "YOLO SCANNING    — searching for drone",
            "NANO":      "NANOTRACK LIVE   — YOLO off, tracking",
            "ROI_CHECK": "YOLO ROI CHECK   — verifying bbox",
            "BW_CHECK":  "B&W VERIFY       — YOLO failed, checking mask",
            "FULL_SCAN": "YOLO FULL SCAN   — B&W also failed, rescuing",
            "MOTION":    "MOTION           — YOLO gated, B&W verifying",
            "EMA":       "EMA ACTIVE       — YOLO+EMA pipeline",
        }
        print(f"[ALGO]  {ts}  {labels.get(algo_id, algo_id)} {extra}")
    def current(self): return self._last or "UNKNOWN"


def _hud_label(algo_id):
    return {
        "DETECT":    "SCANNING",
        "NANO":      "NANOTRACK",
        "ROI_CHECK": "ROI CHECK",
        "BW_CHECK":  "BW CHECK",
        "FULL_SCAN": "FULL SCAN",
        "MOTION":    "MOTION+BW",
        "EMA":       "EMA",
    }.get(algo_id, algo_id)


def _roi_detections(detector, frame, box_xyxy, expand, fw=None, fh=None):
    if fw is None or fh is None:
        fh, fw = frame.shape[:2]
    x1,y1,x2,y2 = box_xyxy
    cx,cy = (x1+x2)/2,(y1+y2)/2
    hw=(x2-x1)/2*expand; hh=(y2-y1)/2*expand
    rx1=max(0,int(cx-hw)); ry1=max(0,int(cy-hh))
    rx2=min(fw,int(cx+hw)); ry2=min(fh,int(cy+hh))
    crop = frame[ry1:ry2,rx1:rx2]
    if crop.size == 0: return []
    dets = detector.run(crop)
    return [(d[0]+rx1,d[1]+ry1,d[2]+rx1,d[3]+ry1,d[4],d[5]) for d in dets]


def _frame_diff(prev_gray, curr_gray):
    if prev_gray is None: return 0.0
    return float(cv2.absdiff(prev_gray, curr_gray).mean())


def _blur_score(gray, box):
    x1,y1,x2,y2 = (int(v) for v in box)
    fh,fw = gray.shape[:2]
    x1=max(0,x1); y1=max(0,y1); x2=min(fw,x2); y2=min(fh,y2)
    if x2-x1<8 or y2-y1<8: return 9999.0
    return float(cv2.Laplacian(gray[y1:y2,x1:x2], cv2.CV_64F).var())


def _is_high_motion(prev_gray, curr_gray, nano, box):
    diff  = _frame_diff(prev_gray, curr_gray)
    blur  = _blur_score(curr_gray, box) if box is not None else 9999.0
    _,_,speed = nano.velocity()
    return (diff>MOTION_DIFF_THRESHOLD or
            blur<BLUR_SHARP_THRESHOLD  or
            speed>VEL_HIGH_THRESHOLD), diff, blur, speed


def _seed_nano(nano, bank, frame, box, frame_n):
    nano.init(frame, box)
    if nano.state == NanoTracker.LOCKED:
        bank.reset()
        saved = bank.try_save(frame, box, prev_box=None)
        if not saved: bank.save(frame, box)
        print(f"[NANO] seeded @ frame {frame_n}  box={box}")
        return True
    print(f"[NANO] seed failed @ frame {frame_n}")
    return False


def main():
    WINDOW    = "Drone Tracker  |  R=reset  Q=quit"
    BW_WINDOW = "B&W Mask"

    if not HEADLESS:
        cv2.namedWindow(WINDOW,    cv2.WINDOW_NORMAL)
        cv2.namedWindow(BW_WINDOW, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(WINDOW,    WIDTH, HEIGHT)
        cv2.resizeWindow(BW_WINDOW, WIDTH//2, HEIGHT//2)
        cv2.moveWindow(BW_WINDOW,   WIDTH+10, 0)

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
        reid_enc    = ReIDEncoder()
        bank        = TemplateBank(reid_enc)
        bw          = BWMaskVerifier()

        tier               = "DETECT"
        _prev_nano_box     = None
        _prev_gray         = None
        _motion_suppress_n = 0

        print("[MAIN] TRACKER_MODE=nano")
        print("[MAIN] B&W mask: used ONLY when YOLO fails OR high motion")
    else:
        tracker = Tracker()
        bw      = BWMaskVerifier()
        print("[MAIN] TRACKER_MODE=ema")

    sender = None
    if HAVE_SENDER:
        try:
            sender = CommandSender(verbose=False)
        except Exception as e:
            print(f"[MAIN] CommandSender init failed ({e})")

    cap, source_label, is_file = open_source()
    cam = CameraThread(cap, is_file=is_file)
    time.sleep(0.3)
    print("\nR=reset  V=video  C=cam  Q=quit\n")

    # video timeline state
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) if is_file else 0
    video_fps    = cap.get(cv2.CAP_PROP_FPS) if is_file else 30
    if video_fps <= 0: video_fps = 30

    _scrub_pos = [None]
    _dragging  = [False]

    def _timeline_mouse(event, x, y, flags, param):
        nonlocal total_frames
        if not is_file or total_frames <= 0:
            return
        fh2, fw2 = param
        TH = 28
        bar_x1 = 70
        bar_x2 = fw2 - 70
        strip_y = fh2 - TH
        if y < strip_y or x < bar_x1 or x > bar_x2:
            return
        ratio = (x - bar_x1) / max(1, bar_x2 - bar_x1)
        target = int(max(0, min(total_frames - 1, round(ratio * max(1, total_frames - 1)))))
        if event == cv2.EVENT_LBUTTONDOWN:
            _scrub_pos[0] = target
            _dragging[0] = True
        elif event == cv2.EVENT_MOUSEMOVE and _dragging[0]:
            _scrub_pos[0] = target
        elif event == cv2.EVENT_LBUTTONUP:
            _dragging[0] = False

    detections = []

    while True:
        ok, frame = cam.read()
        if not ok or frame is None:
            if is_file and cam.is_eof(): cam.reset_video()
            time.sleep(0.005)
            continue

        if is_file:
            actual_pos = int(cam.current_pos())
            frame_n = max(0, actual_pos)
        else:
            frame_n += 1
        fh, fw  = frame.shape[:2]
        aim_x, aim_y = fw//2, fh//2

        if USE_NANO:
            curr_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # ══════════════════════════════════════════════════════════════════════
        #  NANO MODE
        # ══════════════════════════════════════════════════════════════════════
        if USE_NANO:

            # ── DETECT: YOLO only ─────────────────────────────────────────────
            if tier == "DETECT":
                algo_log.log("DETECT")
                detections = detector.run(frame)
                ema_out    = ema_tracker.update(detections)
                out        = ema_out

                if ema_tracker.is_locked and ema_out["box"] is not None:
                    if _seed_nano(nano, bank, frame, ema_out["box"], frame_n):
                        tier               = "NANO"
                        _prev_nano_box     = ema_out["box"]
                        _motion_suppress_n = 0
                        ema_tracker.reset()
                        detections = []
                        algo_log.log("NANO", f"(seeded @ frame {frame_n})")
                        out = nano.update(frame)

                active_tracker = ema_tracker

            # ── NANO: NanoTrack drives ────────────────────────────────────────
            elif tier == "NANO":
                algo_log.log("NANO")
                detections = []
                out = nano.update(frame)

                if out["box"] is not None:

                    # motion detection
                    high_motion, diff, blur, speed = _is_high_motion(
                        _prev_gray, curr_gray, nano, out["box"])
                    if high_motion:
                        _motion_suppress_n = MOTION_SUPPRESS_FRAMES
                        algo_log.log("MOTION",
                            f"(diff={diff:.1f} blur={blur:.0f} spd={speed:.1f})")
                    elif _motion_suppress_n > 0:
                        _motion_suppress_n -= 1
                        high_motion = True
                    if not high_motion and algo_log.current() == "MOTION":
                        algo_log._last = "NANO"

                    # Fix 5: scale drift
                    if nano.scale_drifted(out["box"]):
                        nano.periodic_reseed(frame)

                    # ── CONDITION 2: HIGH MOTION → B&W only ──────────────────
                    if high_motion:
                        if frame_n % BW_MOTION_CHECK_N == 0:
                            bw_ok, bw_sc = bw.verify(frame, out["box"])
                            if not bw_ok:
                                # B&W says drone not here → YOLO rescue
                                full_dets = detector.run(frame)
                                detections = full_dets
                                if full_dets:
                                    best = max(full_dets, key=lambda d:d[4])
                                    if _seed_nano(nano, bank, frame,
                                                  best[:4], frame_n):
                                        algo_log.log("NANO",
                                            f"(motion rescue @ {frame_n})")
                                        out = nano.update(frame)
                                else:
                                    # nothing found — NanoTrack keeps going
                                    algo_log._last = "NANO"

                    # ── NORMAL: YOLO ROI → CONDITION 1 B&W → full scan ───────
                    else:
                        # template save
                        if frame_n % TEMPLATE_SAVE_N == 0:
                            bank.try_save(frame, out["box"],
                                          prev_box=_prev_nano_box)

                        # periodic reseed
                        if frame_n % RESEED_EVERY == 0 and bank.has_templates:
                            is_same, score = bank.verify(frame, out["box"])
                            if is_same:
                                if nano.periodic_reseed(frame):
                                    algo_log._last = "NANO"

                        # YOLO ROI check
                        if tier == "NANO" and frame_n % YOLO_ROI_CHECK_N == 0:
                            algo_log.log("ROI_CHECK")
                            roi_dets = _roi_detections(
                                detector, frame, out["box"],
                                ROI_EXPAND_FACTOR, fw, fh)
                            detections = roi_dets

                            if roi_dets:
                                # YOLO found → continue
                                algo_log._last = "NANO"

                            else:
                                # ── CONDITION 1: YOLO failed → B&W verify ────
                                algo_log.log("BW_CHECK")
                                bw_ok, bw_sc = bw.verify(frame, out["box"])

                                if bw_ok:
                                    # B&W confirms drone still there
                                    algo_log.log("NANO",
                                        f"(BW ok sc={bw_sc:.2f})")
                                else:
                                    # both YOLO and B&W failed → full scan
                                    algo_log.log("FULL_SCAN")
                                    full_dets  = detector.run(frame)
                                    detections = full_dets

                                    if full_dets:
                                        best = max(full_dets,
                                                   key=lambda d:d[4])
                                        if _seed_nano(nano, bank, frame,
                                                      best[:4], frame_n):
                                            _prev_nano_box = tuple(best[:4])
                                            algo_log.log("NANO",
                                                f"(retargeted @ {frame_n})")
                                            out = nano.update(frame)
                                    else:
                                        # nothing found → back to DETECT
                                        tier = "DETECT"
                                        nano.reset()
                                        bank.reset()
                                        ema_tracker.reset()
                                        _prev_nano_box     = None
                                        _motion_suppress_n = 0
                                        algo_log.log("DETECT")
                                        detections = detector.run(frame)
                                        ema_out = ema_tracker.update(detections)
                                        out     = ema_out

                            if tier == "NANO":
                                algo_log._last = "NANO"

                    _prev_nano_box = out["box"]

                elif nano.is_lost:
                    # NanoTrack lost → back to DETECT
                    tier = "DETECT"
                    bank.reset(); ema_tracker.reset()
                    _prev_nano_box     = None
                    _motion_suppress_n = 0
                    algo_log.log("DETECT")
                    detections = detector.run(frame)
                    ema_out    = ema_tracker.update(detections)
                    out        = ema_out

                active_tracker = nano if tier == "NANO" else ema_tracker

            _prev_gray = curr_gray

        # ══════════════════════════════════════════════════════════════════════
        #  EMA MODE
        # ══════════════════════════════════════════════════════════════════════
        else:
            algo_log.log("EMA")
            detections = detector.run(frame)
            out        = tracker.update(detections)
            active_tracker = tracker

        # ── fix center ────────────────────────────────────────────────────────
        if out.get("box") is not None and out.get("center") is None:
            b = out["box"]
            out["center"] = ((b[0]+b[2])//2,(b[1]+b[3])//2)

        # ── unified output ────────────────────────────────────────────────────
        box      = out["box"]
        state    = out["state"]
        delta    = (0,0)
        box_area = 0
        if box is not None and active_tracker.is_locked:
            cx,cy    = out["center"]
            delta    = (cx-aim_x, cy-aim_y)
            box_area = (box[2]-box[0])*(box[3]-box[1])

        fps_c.tick(); fps = fps_c.fps()
        dx,dy    = delta
        algo_tag = algo_log.current()

        # ── command sender ────────────────────────────────────────────────────
        fc_state = {}; follow = False; throttle = 1000
        if sender is not None:
            direction = ("ON" if active_tracker.is_locked
                         and box is not None else "LOST")
            sender.send_direction(direction, active_tracker.is_locked,
                                  dx, dy, box_area)
            fc_state = sender.get_fc_state()
            follow   = sender.is_follow_active()
            throttle = sender.get_throttle()

        attitude = None
        if fc_state:
            attitude = {'yaw':   fc_state.get('yaw',  0.0),
                        'pitch': fc_state.get('pitch',0.0),
                        'roll':  fc_state.get('roll', 0.0)}

        # ── recording ─────────────────────────────────────────────────────────
        blackbox.write(frame, overlay_data={
            "armed":  fc_state.get("armed",False),  "follow": follow,
            "locked": active_tracker.is_locked,      "tracker": state,
            "volt":   fc_state.get("voltage",0.0),  "ch3": throttle,
            "motors": fc_state.get("motors",[0,0,0,0]),
            "roll":   fc_state.get("roll", 0.0),
            "pitch":  fc_state.get("pitch",0.0),
            "yaw":    fc_state.get("yaw",  0.0),
            "dx":dx,"dy":dy,"fps":fps,"area":box_area,
            "algo": algo_tag,
            "templates": bank.template_count if USE_NANO else 0,
        })
        flog.tick(fps=fps, locked=active_tracker.is_locked,
                  direction=("ON TARGET" if box is not None else "LOST"),
                  dx=dx, dy=dy, tracker=state, box_area=box_area,
                  fc_state=fc_state, follow=follow, throttle=throttle)

        # ── display ───────────────────────────────────────────────────────────
        key = 255
        if not HEADLESS:
            display = frame.copy()
            if box is not None:
                display = draw_zoom_inset(display, box)

            locked_state    = active_tracker.LOCKED
            coasting_state  = active_tracker.COASTING
            verifying_state = getattr(active_tracker,'VERIFYING',None)
            tmpl_str = (f" T:{bank.template_count}"
                        if USE_NANO and bank.has_templates else "")

            display = draw_hud(display, {
                'aim':           (aim_x,aim_y),
                'detections':    detections,
                'fps':           fps,
                'lock_active':   active_tracker.is_locked,
                'predicted_box': box if state==coasting_state  else None,
                'matched_box':   box if state in (locked_state,
                                                  verifying_state) else None,
                'delta':         delta,
                'tracker':       active_tracker,
                'attitude':      attitude,
                'source_label':  (f"{source_label} [{state}]"
                                  f"[{_hud_label(algo_tag)}]{tmpl_str}"),
            })
            display = draw_timeline(
                display,
                frame_number=frame_n,
                total_frames=total_frames,
                fps=video_fps,
                visible=is_file and total_frames > 0,
            )
            cv2.setMouseCallback(WINDOW, _timeline_mouse, param=(fh, fw))
            if _scrub_pos[0] is not None:
                cam.seek(_scrub_pos[0])
                frame_n = _scrub_pos[0]
                _scrub_pos[0] = None
            cv2.imshow(WINDOW, display)

            # B&W mask side window — always visible
            bw.show_window(frame, box, BW_WINDOW)

            raw_key = cv2.waitKey(1)
            key     = raw_key & 0xFF

        # ── keys ──────────────────────────────────────────────────────────────
        def _reset():
            nonlocal tier,_prev_nano_box,_prev_gray,_motion_suppress_n
            nano.reset(); ema_tracker.reset(); bank.reset()
            tier="DETECT"; _prev_nano_box=None
            _prev_gray=None; _motion_suppress_n=0

        # ── A/D: skip ±10s ───────────────────────────────────────────────
        if is_file and total_frames > 0:
            skip_f = int(video_fps * 10)
            if key == ord('d'):
                new_f = min(total_frames - 1, max(0, frame_n + skip_f))
                cam.seek(new_f)
                frame_n = new_f
                print(f"[SKIP] +10s → frame {frame_n}")
            elif key == ord('a'):
                new_f = max(0, frame_n - skip_f)
                cam.seek(new_f)
                frame_n = new_f
                print(f"[SKIP] -10s → frame {frame_n}")

        if key == ord('q'): break
        elif key == ord('r'):
            _reset() if USE_NANO else tracker.reset()
            print("[MAIN] Reset")
        elif key == ord('v'):
            try:
                cam.release()
                cap,source_label,is_file = open_source("browse")
                cam = CameraThread(cap,is_file=is_file)
                time.sleep(0.3)
                total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) if is_file else 0
                video_fps = cap.get(cv2.CAP_PROP_FPS) if is_file else 30
                if video_fps <= 0: video_fps = 30
                frame_n = 0
                _reset() if USE_NANO else tracker.reset()
                print(f"[MAIN] Loaded: {source_label}  frames={total_frames}  fps={video_fps}")
            except Exception as e:
                print(f"[MAIN] video open failed: {e}")
        elif key == ord('c'):
            try:
                cam.release()
                cap,source_label,is_file = open_source()
                cam = CameraThread(cap,is_file=is_file)
                time.sleep(0.3)
                total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) if is_file else 0
                video_fps = cap.get(cv2.CAP_PROP_FPS) if is_file else 30
                if video_fps <= 0: video_fps = 30
                frame_n = 0
                _reset() if USE_NANO else tracker.reset()
                print(f"[MAIN] Loaded: {source_label}")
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
            with open("crash_log.txt","w") as f:
                traceback.print_exc(file=f)
        except Exception: pass
        sys.exit(1)
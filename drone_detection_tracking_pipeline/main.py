"""Drone detection and tracking demo for camera or video input."""

import argparse
import sys
import time
import traceback

import cv2

from camera import CameraThread, open_source
from config import (
    BLUR_SHARP_THRESHOLD,
    HEADLESS,
    MOTION_DIFF_THRESHOLD,
    MOTION_SUPPRESS_FRAMES,
    RESEED_EVERY,
    ROI_EXPAND_FACTOR,
    YOLO_TILE_OVERLAP,
    YOLO_TILE_MIN_SIZE,
    TEMPLATE_SAVE_N,
    TRACKER_MODE,
    VEL_HIGH_THRESHOLD,
    WIDTH,
    HEIGHT,
    YOLO_VERIFY_EVERY,
)
from detection import Detector
from gui import draw_hud, draw_timeline, draw_zoom_inset
from tracking.nanotrack import NanoTracker
from tracking.reid import ReIDEncoder
from tracking.template_bank import TemplateBank
from tracking.tracker import Tracker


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
        elapsed = self.ts[-1] - self.ts[0]
        return (len(self.ts) - 1) / elapsed if elapsed > 0 else 0.0


class AlgoLogger:
    def __init__(self):
        self._last = None

    def log(self, algo_id, extra=""):
        if algo_id == self._last:
            return
        self._last = algo_id
        ts = time.strftime("%H:%M:%S")
        labels = {
            "DETECT": "YOLO SCANNING    — searching for drone",
            "NANO": "NANOTRACK LIVE   — YOLO off, tracking",
            "ROI_CHECK": "YOLO ROI CHECK   — verifying bbox",
            "BW_CHECK": "B&W VERIFY       — YOLO failed, checking mask",
            "FULL_SCAN": "YOLO FULL SCAN   — B&W also failed, rescuing",
            "MOTION": "MOTION           — YOLO gated, B&W verifying",
            "EMA": "EMA ACTIVE       — YOLO+EMA pipeline",
        }
        print(f"[ALGO]  {ts}  {labels.get(algo_id, algo_id)} {extra}")

    def current(self):
        return self._last or "UNKNOWN"


def _hud_label(algo_id):
    return {
        "DETECT": "SCANNING",
        "NANO": "NANOTRACK",
        "ROI_CHECK": "ROI CHECK",
        "BW_CHECK": "BW CHECK",
        "FULL_SCAN": "FULL SCAN",
        "MOTION": "MOTION+BW",
        "EMA": "EMA",
    }.get(algo_id, algo_id)


def _roi_detections(detector, frame, box_xyxy, expand, fw=None, fh=None):
    if fw is None or fh is None:
        fh, fw = frame.shape[:2]
    x1, y1, x2, y2 = box_xyxy
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    hw = (x2 - x1) / 2 * expand
    hh = (y2 - y1) / 2 * expand
    rx1 = max(0, int(cx - hw))
    ry1 = max(0, int(cy - hh))
    rx2 = min(fw, int(cx + hw))
    ry2 = min(fh, int(cy + hh))
    crop = frame[ry1:ry2, rx1:rx2]
    if crop.size == 0:
        return []
    dets = detector.run(crop)
    return [(d[0] + rx1, d[1] + ry1, d[2] + rx1, d[3] + ry1, d[4], d[5]) for d in dets]


def _tile_scan(detector, frame):
    return detector.run_tiled(frame, tile_overlap=YOLO_TILE_OVERLAP, min_tile_size=YOLO_TILE_MIN_SIZE)


def _frame_diff(prev_gray, curr_gray):
    if prev_gray is None:
        return 0.0
    return float(cv2.absdiff(prev_gray, curr_gray).mean())


def _blur_score(gray, box):
    x1, y1, x2, y2 = (int(v) for v in box)
    fh, fw = gray.shape[:2]
    x1 = max(0, x1)
    y1 = max(0, y1)
    x2 = min(fw, x2)
    y2 = min(fh, y2)
    if x2 - x1 < 8 or y2 - y1 < 8:
        return 9999.0
    return float(cv2.Laplacian(gray[y1:y2, x1:x2], cv2.CV_64F).var())


def _is_high_motion(prev_gray, curr_gray, nano, box):
    diff = _frame_diff(prev_gray, curr_gray)
    blur = _blur_score(curr_gray, box) if box is not None else 9999.0
    _, _, speed = nano.velocity()
    return (
        diff > MOTION_DIFF_THRESHOLD or blur < BLUR_SHARP_THRESHOLD or speed > VEL_HIGH_THRESHOLD,
        diff,
        blur,
        speed,
    )


def _seed_nano(nano, bank, frame, box, frame_n):
    nano.init(frame, box)
    if nano.state == NanoTracker.LOCKED:
        bank.reset()
        saved = bank.try_save(frame, box, prev_box=None)
        if not saved:
            bank.save(frame, box)
        print(f"[NANO] seeded @ frame {frame_n}  box={box}")
        return True
    print(f"[NANO] seed failed @ frame {frame_n}")
    return False


def _center_xy(box):
    if box is None:
        return None
    x1, y1, x2, y2 = box
    return ((x1 + x2) // 2, (y1 + y2) // 2)


def build_arg_parser():
    parser = argparse.ArgumentParser(description="Drone detection and tracking demo")
    parser.add_argument("--source", default=None, help="Camera index, video file path, or browse")
    parser.add_argument("--headless", action="store_true", help="Disable all OpenCV windows")
    parser.add_argument("--mode", choices=["nano", "ema"], default=TRACKER_MODE, help="Tracking mode")
    parser.add_argument("--yolo-model", default=None, help="Path to the YOLO ONNX model")
    parser.add_argument("--nano-backbone", default=None, help="Path to NanoTrack backbone ONNX")
    parser.add_argument("--nano-head", default=None, help="Path to NanoTrack head ONNX")
    return parser


def main():
    args = build_arg_parser().parse_args()
    window = "Drone Detection and Tracking | R=reset Q=quit"

    if not HEADLESS and not args.headless:
        cv2.namedWindow(window, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(window, WIDTH, HEIGHT)

    detector = Detector(model_path=args.yolo_model)
    fps_c = FPSCounter()
    algo_log = AlgoLogger()
    frame_n = 0

    use_nano = args.mode == "nano"
    if use_nano:
        nano = NanoTracker(backbone_path=args.nano_backbone, head_path=args.nano_head)
        ema_tracker = Tracker()
        reid_enc = ReIDEncoder()
        bank = TemplateBank(reid_enc)
        tier = "DETECT"
        _prev_nano_box = None
        _prev_gray = None
        _motion_suppress_n = 0
        print("[MAIN] tracking mode = nano")
    else:
        tracker = Tracker()
        print("[MAIN] tracking mode = ema")

    cap, source_label, is_file = open_source(args.source)
    cam = CameraThread(cap, is_file=is_file)
    time.sleep(0.3)

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) if is_file else 0
    video_fps = cap.get(cv2.CAP_PROP_FPS) if is_file else 30
    if video_fps <= 0:
        video_fps = 30

    _scrub_pos = [None]
    _dragging = [False]

    def _timeline_mouse(event, x, y, flags, param):
        nonlocal total_frames
        if not is_file or total_frames <= 0:
            return
        fh2, fw2 = param
        th = 28
        bar_x1 = 70
        bar_x2 = fw2 - 70
        strip_y = fh2 - th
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
            if is_file and cam.is_eof():
                cam.reset_video()
            time.sleep(0.005)
            continue

        if is_file:
            actual_pos = int(cam.current_pos())
            frame_n = max(0, actual_pos)
        else:
            frame_n += 1

        fh, fw = frame.shape[:2]
        aim_x, aim_y = fw // 2, fh // 2

        if use_nano:
            curr_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

            if tier == "DETECT":
                algo_log.log("DETECT")
                detections = detector.run(frame)
                ema_out = ema_tracker.update(detections)
                out = ema_out

                if ema_tracker.is_locked and ema_out["box"] is not None:
                    if _seed_nano(nano, bank, frame, ema_out["box"], frame_n):
                        tier = "NANO"
                        _prev_nano_box = ema_out["box"]
                        _motion_suppress_n = 0
                        ema_tracker.reset()
                        detections = []
                        algo_log.log("NANO", f"(seeded @ frame {frame_n})")
                        out = nano.update(frame)

                active_tracker = ema_tracker

            elif tier == "NANO":
                algo_log.log("NANO")
                detections = []
                out = nano.update(frame)

                if out["box"] is not None:
                    track_xy = _center_xy(out["box"])
                    print(f"[TRACK] frame={frame_n} x={track_xy[0]} y={track_xy[1]} state={out['state']}")
                    high_motion, diff, blur, speed = _is_high_motion(_prev_gray, curr_gray, nano, out["box"])
                    if high_motion:
                        _motion_suppress_n = MOTION_SUPPRESS_FRAMES
                        algo_log.log("MOTION", f"(diff={diff:.1f} blur={blur:.0f} spd={speed:.1f})")
                    elif _motion_suppress_n > 0:
                        _motion_suppress_n -= 1
                        high_motion = True
                    if not high_motion and algo_log.current() == "MOTION":
                        algo_log._last = "NANO"

                    if nano.scale_drifted(out["box"]):
                        nano.periodic_reseed(frame)

                    if high_motion:
                        if frame_n % YOLO_VERIFY_EVERY == 0:
                            algo_log.log("ROI_CHECK")
                            tile_dets = _tile_scan(detector, frame)
                            detections = tile_dets
                            if tile_dets:
                                best = max(tile_dets, key=lambda d: d[4])
                                if _seed_nano(nano, bank, frame, best[:4], frame_n):
                                    algo_log.log("NANO", f"(motion tile rescue @ {frame_n})")
                                    out = nano.update(frame)
                            else:
                                full_dets = detector.run(frame)
                                detections = full_dets
                                if full_dets:
                                    best = max(full_dets, key=lambda d: d[4])
                                    if _seed_nano(nano, bank, frame, best[:4], frame_n):
                                        algo_log.log("NANO", f"(motion full rescue @ {frame_n})")
                                        out = nano.update(frame)
                    else:
                        if frame_n % TEMPLATE_SAVE_N == 0:
                            bank.try_save(frame, out["box"], prev_box=_prev_nano_box)

                        if frame_n % RESEED_EVERY == 0 and bank.has_templates:
                            is_same, score = bank.verify(frame, out["box"])
                            if is_same and nano.periodic_reseed(frame):
                                algo_log._last = "NANO"

                        if tier == "NANO" and frame_n % YOLO_VERIFY_EVERY == 0:
                            algo_log.log("ROI_CHECK")
                            roi_dets = _roi_detections(detector, frame, out["box"], ROI_EXPAND_FACTOR, fw, fh)
                            detections = roi_dets

                            if roi_dets:
                                algo_log._last = "NANO"
                            else:
                                algo_log.log("TILE_SCAN")
                                tile_dets = _tile_scan(detector, frame)
                                detections = tile_dets
                                if tile_dets:
                                    best = max(tile_dets, key=lambda d: d[4])
                                    if _seed_nano(nano, bank, frame, best[:4], frame_n):
                                        _prev_nano_box = tuple(best[:4])
                                        algo_log.log("NANO", f"(tile rescued @ {frame_n})")
                                        out = nano.update(frame)
                                else:
                                    full_dets = detector.run(frame)
                                    detections = full_dets

                                    if full_dets:
                                        best = max(full_dets, key=lambda d: d[4])
                                        if _seed_nano(nano, bank, frame, best[:4], frame_n):
                                            _prev_nano_box = tuple(best[:4])
                                            algo_log.log("NANO", f"(retargeted @ {frame_n})")
                                            out = nano.update(frame)
                                    else:
                                        tier = "DETECT"
                                        nano.reset()
                                        bank.reset()
                                        ema_tracker.reset()
                                        _prev_nano_box = None
                                        _motion_suppress_n = 0
                                        algo_log.log("DETECT")
                                        detections = detector.run(frame)
                                        ema_out = ema_tracker.update(detections)
                                        out = ema_out

                            if tier == "NANO":
                                algo_log._last = "NANO"

                    _prev_nano_box = out["box"]

                elif nano.is_lost:
                    tier = "DETECT"
                    bank.reset()
                    ema_tracker.reset()
                    _prev_nano_box = None
                    _motion_suppress_n = 0
                    algo_log.log("DETECT")
                    detections = detector.run(frame)
                    ema_out = ema_tracker.update(detections)
                    out = ema_out

                active_tracker = nano if tier == "NANO" else ema_tracker

            _prev_gray = curr_gray

        else:
            algo_log.log("EMA")
            detections = detector.run(frame)
            out = tracker.update(detections)
            active_tracker = tracker

        if out.get("box") is not None:
            track_xy = _center_xy(out["box"])
        else:
            track_xy = None

        if out.get("box") is not None and out.get("center") is None:
            b = out["box"]
            out["center"] = ((b[0] + b[2]) // 2, (b[1] + b[3]) // 2)

        box = out["box"]
        state = out["state"]
        delta = (0, 0)
        box_area = 0
        if box is not None and active_tracker.is_locked:
            cx, cy = out["center"]
            delta = (cx - aim_x, cy - aim_y)
            box_area = (box[2] - box[0]) * (box[3] - box[1])

        fps_c.tick()
        fps = fps_c.fps()
        dx, dy = delta
        algo_tag = algo_log.current()

        key = 255
        if not HEADLESS and not args.headless:
            display = frame.copy()
            if box is not None:
                display = draw_zoom_inset(display, box)

            locked_state = active_tracker.LOCKED
            coasting_state = active_tracker.COASTING
            verifying_state = getattr(active_tracker, "VERIFYING", None)
            tmpl_str = f" T:{bank.template_count}" if use_nano and bank.has_templates else ""

            display = draw_hud(display, {
                "aim": (aim_x, aim_y),
                "detections": detections,
                "fps": fps,
                "lock_active": active_tracker.is_locked,
                "predicted_box": box if state == coasting_state else None,
                "matched_box": box if state in (locked_state, verifying_state) else None,
                "delta": delta,
                "track_xy": track_xy,
                "tracker": active_tracker,
                "source_label": f"{source_label} [{state}][{_hud_label(algo_tag)}]{tmpl_str}",
            })
            display = draw_timeline(
                display,
                frame_number=frame_n,
                total_frames=total_frames,
                fps=video_fps,
                visible=is_file and total_frames > 0,
            )
            cv2.setMouseCallback(window, _timeline_mouse, param=(fh, fw))
            if _scrub_pos[0] is not None:
                cam.seek(_scrub_pos[0])
                frame_n = _scrub_pos[0]
                _scrub_pos[0] = None
            cv2.imshow(window, display)
            key = cv2.waitKey(1) & 0xFF

        def _reset():
            nonlocal tier, _prev_nano_box, _prev_gray, _motion_suppress_n
            nano.reset()
            ema_tracker.reset()
            bank.reset()
            tier = "DETECT"
            _prev_nano_box = None
            _prev_gray = None
            _motion_suppress_n = 0

        if is_file and total_frames > 0:
            skip_f = int(video_fps * 10)
            if key == ord("d"):
                new_f = min(total_frames - 1, max(0, frame_n + skip_f))
                cam.seek(new_f)
                frame_n = new_f
                print(f"[SKIP] +10s → frame {frame_n}")
            elif key == ord("a"):
                new_f = max(0, frame_n - skip_f)
                cam.seek(new_f)
                frame_n = new_f
                print(f"[SKIP] -10s → frame {frame_n}")

        if key == ord("q"):
            break
        elif key == ord("r"):
            _reset() if use_nano else tracker.reset()
            print("[MAIN] Reset")
        elif key == ord("v"):
            try:
                cam.release()
                cap, source_label, is_file = open_source("browse")
                cam = CameraThread(cap, is_file=is_file)
                time.sleep(0.3)
                total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) if is_file else 0
                video_fps = cap.get(cv2.CAP_PROP_FPS) if is_file else 30
                if video_fps <= 0:
                    video_fps = 30
                frame_n = 0
                _reset() if use_nano else tracker.reset()
                print(f"[MAIN] Loaded: {source_label}  frames={total_frames}  fps={video_fps}")
            except Exception as exc:
                print(f"[MAIN] video open failed: {exc}")
        elif key == ord("c"):
            try:
                cam.release()
                cap, source_label, is_file = open_source()
                cam = CameraThread(cap, is_file=is_file)
                time.sleep(0.3)
                total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) if is_file else 0
                video_fps = cap.get(cv2.CAP_PROP_FPS) if is_file else 30
                if video_fps <= 0:
                    video_fps = 30
                frame_n = 0
                _reset() if use_nano else tracker.reset()
                print(f"[MAIN] Loaded: {source_label}")
            except Exception as exc:
                print(f"[MAIN] cam open failed: {exc}")

    cam.release()
    if not HEADLESS and not args.headless:
        cv2.destroyAllWindows()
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

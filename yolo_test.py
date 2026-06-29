"""
yolo_test.py  —  standalone YOLO detection tester
==================================================
Load a video file and run YOLO detection on every frame.
Shows bbox, class, confidence on screen.

Controls:
  V        → browse and load video file
  SPACE    → pause / resume
  S        → step one frame (when paused)
  A        → skip back 10 seconds
  D        → skip forward 10 seconds
  R        → restart video from beginning
  Q        → quit
"""

import cv2
import os
import sys

# ── config ────────────────────────────────────────────────────────────────────
YOLO_MODEL   = "models/best1_qnn.onnx"   # your model
CONF_THRESH  = 0.25                        # detection confidence threshold
WINDOW       = "YOLO Test  |  V=video  SPACE=pause  R=restart  Q=quit"

# ── try importing detector from your project ──────────────────────────────────
try:
    from detection import Detector, CLASSES
    print("[YOLO] Using project Detector class")
    USE_PROJECT_DETECTOR = True
except ImportError:
    print("[YOLO] detection.py not found — using standalone ONNX loader")
    USE_PROJECT_DETECTOR = False


# ── standalone YOLO ONNX detector (if detection.py not available) ─────────────
class StandaloneDetector:
    def __init__(self, model_path, conf=0.25):
        if not os.path.exists(model_path):
            print(f"[YOLO] Model not found: {model_path}")
            self.net = None
            return
        self.net  = cv2.dnn.readNetFromONNX(model_path)
        self.conf = conf
        self.classes = ["drone"]   # update if you have more classes
        print(f"[YOLO] Loaded: {model_path}")

    def run(self, frame):
        if self.net is None:
            return []
        h, w = frame.shape[:2]
        blob = cv2.dnn.blobFromImage(
            frame, 1/255.0, (640, 640),
            swapRB=True, crop=False)
        self.net.setInput(blob)
        outputs = self.net.forward()
        # parse YOLOv8 output
        dets = []
        out  = outputs[0].T if outputs[0].shape[0] < outputs[0].shape[1] \
               else outputs[0]
        for row in out:
            scores = row[4:]
            cls_id = int(scores.argmax())
            conf   = float(scores[cls_id])
            if conf < self.conf:
                continue
            cx, cy, bw, bh = row[:4]
            x1 = int((cx - bw/2) * w / 640)
            y1 = int((cy - bh/2) * h / 640)
            x2 = int((cx + bw/2) * w / 640)
            y2 = int((cy + bh/2) * h / 640)
            dets.append((x1, y1, x2, y2, conf, cls_id))
        return dets


# ── video browser ─────────────────────────────────────────────────────────────
def browse_video():
    """Open file dialog to select video."""
    try:
        import tkinter as tk
        from tkinter import filedialog
        root = tk.Tk()
        root.withdraw()
        path = filedialog.askopenfilename(
            title="Select video file",
            filetypes=[
                ("Video files", "*.mp4 *.avi *.mov *.mkv *.MP4 *.AVI"),
                ("All files",   "*.*"),
            ]
        )
        root.destroy()
        return path if path else None
    except Exception as e:
        print(f"[YOLO] File dialog error: {e}")
        print("[YOLO] Enter video path manually:")
        return input("Path: ").strip() or None


# ── draw detections ───────────────────────────────────────────────────────────
def draw_dets(frame, dets, classes):
    for d in dets:
        x1, y1, x2, y2, conf, cls_id = d[:6]
        x1,y1,x2,y2 = int(x1),int(y1),int(x2),int(y2)
        cls_name = classes[int(cls_id)] if int(cls_id) < len(classes) else str(cls_id)
        label    = f"{cls_name} {conf:.2f}"
        col      = (0, 255, 0)

        cv2.rectangle(frame, (x1,y1), (x2,y2), col, 2)
        cv2.putText(frame, label, (x1, max(y1-6, 12)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 1)
        # center dot
        cx, cy = (x1+x2)//2, (y1+y2)//2
        cv2.circle(frame, (cx,cy), 4, col, -1)
    return frame


# ── main ──────────────────────────────────────────────────────────────────────
def main():
    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW, 1280, 720)

    # init detector
    if USE_PROJECT_DETECTOR:
        detector = Detector()
        classes  = CLASSES if hasattr(sys.modules[__name__], 'CLASSES') \
                   else ["drone"]
    else:
        detector = StandaloneDetector(YOLO_MODEL, CONF_THRESH)
        classes  = detector.classes if hasattr(detector, 'classes') else ["drone"]

    cap      = None
    paused   = False
    frame_n  = 0
    det_count = 0
    video_path = None

    def load_video(path):
        nonlocal cap, frame_n, det_count, paused, video_path
        if not path:
            return False
        c = cv2.VideoCapture(path)
        if not c.isOpened():
            print(f"[YOLO] Cannot open: {path}")
            return False
        if cap is not None:
            cap.release()
        cap        = c
        frame_n    = 0
        det_count  = 0
        paused     = False
        video_path = path
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps   = cap.get(cv2.CAP_PROP_FPS)
        w     = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h     = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        print(f"[YOLO] Loaded: {os.path.basename(path)}")
        print(f"[YOLO] {w}x{h}  {fps:.1f}fps  {total} frames"
              f"  ({total/fps:.1f}s)")
        return True

    # prompt on start
    print("\nPress V in the window to load a video, or enter path now.")
    path = browse_video()
    if path:
        load_video(path)

    while True:
        if cap is not None and not paused:
            ok, frame = cap.read()
            if not ok:
                # end of video
                paused = True
                print(f"[YOLO] End of video  |  {frame_n} frames"
                      f"  |  detections: {det_count}")
                continue

            frame_n += 1
            display = frame.copy()

            # run YOLO
            dets = detector.run(frame)
            if dets:
                det_count += len(dets)
                draw_dets(display, dets, classes)

            # info overlay
            total_f = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            fh, fw  = display.shape[:2]

            cv2.putText(display,
                        f"Frame: {frame_n}/{total_f}"
                        f"  Dets: {len(dets)}"
                        f"  Total dets: {det_count}",
                        (8, 22),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0,255,180), 1)

            if video_path:
                cv2.putText(display,
                            os.path.basename(video_path),
                            (8, fh-10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180,180,180), 1)

            cv2.putText(display,
                        "SPACE=pause  R=restart  V=video  Q=quit",
                        (fw-340, fh-10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (140,140,140), 1)

            cv2.imshow(WINDOW, display)

        elif cap is None:
            # no video loaded — show blank screen
            blank = __import__('numpy').zeros((480, 640, 3),
                                              dtype=__import__('numpy').uint8)
            cv2.putText(blank, "Press V to load a video",
                        (160, 240), cv2.FONT_HERSHEY_SIMPLEX,
                        0.8, (180,180,180), 1)
            cv2.imshow(WINDOW, blank)

        else:
            # paused — just wait
            pass

        key = cv2.waitKey(1) & 0xFF

        if key == ord('q'):
            break

        elif key == ord('a') or key == ord('d'):
            if cap is not None and total_f > 0:
                skip_f = int(cap.get(cv2.CAP_PROP_FPS) * 10)
                if key == ord('d'):
                    new_f = min(total_f - 1, max(0, frame_n + skip_f))
                    print(f"[SKIP] +10s → frame {new_f}")
                else:
                    new_f = max(0, frame_n - skip_f)
                    print(f"[SKIP] -10s → frame {new_f}")
                cap.set(cv2.CAP_PROP_POS_FRAMES, new_f)
                frame_n = new_f

        elif key == ord('v'):
            path = browse_video()
            load_video(path)

        elif key == ord(' '):
            if cap is not None:
                paused = not paused
                print(f"[YOLO] {'Paused' if paused else 'Resumed'}"
                      f" @ frame {frame_n}")

        elif key == ord('s'):
            # step one frame while paused
            if cap is not None and paused:
                ok, frame = cap.read()
                if ok:
                    frame_n += 1
                    display = frame.copy()
                    dets = detector.run(frame)
                    if dets:
                        det_count += len(dets)
                        draw_dets(display, dets, classes)
                    cv2.putText(display,
                                f"PAUSED  Frame: {frame_n}  Dets: {len(dets)}",
                                (8, 22),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0,200,255), 1)
                    cv2.imshow(WINDOW, display)

        elif key == ord('r'):
            if cap is not None:
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                frame_n   = 0
                det_count = 0
                paused    = False
                print("[YOLO] Restarted")

    if cap is not None:
        cap.release()
    cv2.destroyAllWindows()
    print(f"[YOLO] Exit  |  frames={frame_n}  total_dets={det_count}")


if __name__ == "__main__":
    main()
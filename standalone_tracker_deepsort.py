"""
standalone_tracker_deepsort.py — Headless Radxa Dragon Q6A drone/object tracker
with a Flask touch-to-track web UI.

Detector: models/phase1_qnn.bin via detection.Detector (QNN/HTP NPU).
Tracker:  DeepSort (deep_sort_realtime) running on top of NPU detections.

This mirrors the architecture of your NanoTrack standalone_tracker.py
(same Flask UI, same GStreamer camera open, same threading model) but
swaps the tracking backend for YOLOv8n (NPU) + DeepSORT.

Usage (on the Radxa board, inside myenv):
    python3 standalone_tracker_deepsort.py

Then open http://<board-ip>:8000/ from a phone/tablet/PC browser
and tap or drag on the video to select an object to track.
"""

import os
import sys
import cv2
import time
import threading
import collections
import numpy as np

# Your existing NPU detector (qai_appbuilder / QNN HTP) — unchanged.
from detection import Detector

from deep_sort_realtime.deepsort_tracker import DeepSort

# Constant dummy "embedding" reused for every detection when embedder=None.
# IMPORTANT: must NOT be a zero vector -- cosine similarity divides by the
# vector's norm, and a zero-norm vector produces NaN, which crashes
# linear_sum_assignment. A constant non-zero vector keeps cosine distance
# identically 0 between any two detections (well-defined, not NaN), so
# appearance gating becomes a no-op and matching falls back to motion/IOU.
_DUMMY_EMBED = np.ones(1, dtype=np.float32)

# ─────────────────────────────────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────────────────────────────────
WIDTH = 640
HEIGHT = 480
CAMERA_INDEX_FALLBACK = 0

JPEG_QUALITY = 80
STREAM_MAX_FPS = 30
STREAM_MIN_INTERVAL = 1.0 / STREAM_MAX_FPS

FLASK_HOST = "0.0.0.0"
FLASK_PORT = 8000

MIN_BOX_SIZE = 8

# Set True to print raw NPU detections every frame to the console while
# debugging why nothing locks/tracks. Turn off once it's working -- it
# will spam your terminal and cost a small amount of FPS.
DEBUG_DETECTIONS = False

FPS_LOG_EVERY_SEC = 2.0
FPS_WINDOW = 30

TARGET_FPS = 30
GST_PIPELINE = (
    "libcamerasrc ! "
    f"video/x-raw,width={WIDTH},height={HEIGHT},framerate={TARGET_FPS}/1 ! "
    "videoconvert ! "
    "video/x-raw,format=BGR ! "
    "appsink drop=true max-buffers=1 sync=false"
)


# ─────────────────────────────────────────────────────────────────────────
# CAMERA
# ─────────────────────────────────────────────────────────────────────────
def open_camera():
    cap = cv2.VideoCapture(GST_PIPELINE, cv2.CAP_GSTREAMER)
    if cap.isOpened():
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        print(f"[CAM] Opened CSI camera via GStreamer pipeline "
              f"({WIDTH}x{HEIGHT})")
        return cap

    print("[CAM] GStreamer pipeline failed to open — "
          f"falling back to cv2.VideoCapture({CAMERA_INDEX_FALLBACK})")
    cap = cv2.VideoCapture(CAMERA_INDEX_FALLBACK)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, HEIGHT)
    if not cap.isOpened():
        print("[CAM] ERROR: could not open any camera source.")
        sys.exit(1)
    print("[CAM] Opened fallback camera")
    return cap


# ─────────────────────────────────────────────────────────────────────────
# DETECTOR (NPU) + DEEPSORT WRAPPER
# ─────────────────────────────────────────────────────────────────────────
class DeepSortTracker:
    """
    Wraps your NPU Detector (QNN/HTP) + DeepSort tracking, but exposes a
    NanoTrack/CSRT-like interface: init(frame, box) locks onto whichever
    track_id overlaps that box; update(frame) returns (box, locked)
    for that same track_id every frame after.

    detector.run(frame) is expected to return:
        [(x1, y1, x2, y2, score, cls_id), ...]
    (this matches detection.Detector.run exactly)
    """

    def __init__(self, detector):
        self.detector = detector
        self.ds = DeepSort(
            max_age=30,
            n_init=2,
            nms_max_overlap=1.0,
            max_cosine_distance=0.3,
            nn_budget=None,
            embedder=None,   # skip MobileNet appearance embedding (CPU-heavy)
        )
        self.target_id = None
        self._locked = False
        self.last_npu_ok = False

    def _detect(self, frame, debug=False):
        """Run NPU detector, convert (x1,y1,x2,y2,score,cls) -> DeepSort's
        expected ([x,y,w,h], conf, cls) format."""
        raw_dets = self.detector.run(frame)
        self.last_npu_ok = getattr(self.detector, "npu_ok", True)

        if debug:
            print(f"[DEBUG] npu_ok={self.last_npu_ok} raw_dets={raw_dets}")

        detections = []
        for (x1, y1, x2, y2, score, cls) in raw_dets:
            w, h = x2 - x1, y2 - y1
            if w < MIN_BOX_SIZE or h < MIN_BOX_SIZE:
                continue
            detections.append(([float(x1), float(y1), float(w), float(h)],
                                float(score), int(cls)))
        return detections

    def init(self, frame, box_xyxy):
        """
        Called when user taps/drags a selection (manual mode only).
        Run one detect+update pass and pick whichever confirmed track's
        box best overlaps the user's selection.
        """
        detections = self._detect(frame, debug=DEBUG_DETECTIONS)
        # embedder=None requires explicit `embeds` (not `frame`) or it raises.
        # A constant dummy vector per detection skips real appearance-feature
        # compute entirely -- matching falls back to motion/IOU (max_iou_distance),
        # which is all we need for a single-class detector.
        embeds = [_DUMMY_EMBED for _ in detections]
        tracks = self.ds.update_tracks(detections, embeds=embeds)

        sx1, sy1, sx2, sy2 = box_xyxy
        scx, scy = (sx1 + sx2) / 2, (sy1 + sy2) / 2

        best_id = None
        best_dist = float("inf")
        for t in tracks:
            if not t.is_confirmed():
                continue
            tx1, ty1, tx2, ty2 = t.to_ltrb()
            tcx, tcy = (tx1 + tx2) / 2, (ty1 + ty2) / 2
            dist = (tcx - scx) ** 2 + (tcy - scy) ** 2
            if dist < best_dist:
                best_dist = dist
                best_id = t.track_id

        if best_id is None:
            self._locked = False
            return False

        self.target_id = best_id
        self._locked = True
        return True

    def update(self, frame, auto_lock=True):
        """
        Run detection + DeepSort update every frame.

        auto_lock=True (default): if no target is currently locked, this
        will automatically lock onto the highest-confidence confirmed
        track as soon as one appears -- no tap/select needed. This is the
        right mode for a single-class detector (e.g. "drone") where any
        detection IS the object you want.

        Returns (box, locked) for the tracked target, or (None, False).
        """
        detections = self._detect(frame, debug=DEBUG_DETECTIONS)
        # embedder=None requires explicit `embeds` (not `frame`) or it raises.
        embeds = [_DUMMY_EMBED for _ in detections]
        tracks = self.ds.update_tracks(detections, embeds=embeds)

        confirmed = [t for t in tracks if t.is_confirmed()]

        # Auto-lock: no target yet, but a confirmed track exists -> grab it
        if self.target_id is None and auto_lock and confirmed:
            best = max(
                confirmed,
                key=lambda t: getattr(t, "det_conf", None) or 0.0,
            )
            self.target_id = best.track_id

        if self.target_id is None:
            self._locked = False
            return None, False

        for t in confirmed:
            if t.track_id == self.target_id:
                x1, y1, x2, y2 = map(int, t.to_ltrb())
                self._locked = True
                return (x1, y1, x2, y2), True

        # target not found this frame (occluded/missed) -- keep target_id,
        # DeepSort's max_age handles internal re-acquisition. If it never
        # comes back within max_age, drop it so auto_lock can grab the
        # next drone that appears.
        still_alive = any(t.track_id == self.target_id for t in tracks)
        if not still_alive:
            self.target_id = None

        self._locked = False
        return None, False

    def reset(self):
        self.target_id = None
        self._locked = False

    @property
    def is_active(self):
        return self.target_id is not None


# ─────────────────────────────────────────────────────────────────────────
# SHARED STATE
# ─────────────────────────────────────────────────────────────────────────
_frame_lock = threading.Lock()
_latest_jpeg = None
_latest_jpeg_version = 0

_selection_lock = threading.Lock()
_pending_selection = None

_fps_lock = threading.Lock()
_current_fps = 0.0

_shutdown = threading.Event()


def set_current_fps(fps):
    global _current_fps
    with _fps_lock:
        _current_fps = fps


def get_current_fps():
    with _fps_lock:
        return _current_fps


def push_frame_jpeg(jpeg_bytes):
    global _latest_jpeg, _latest_jpeg_version
    with _frame_lock:
        _latest_jpeg = jpeg_bytes
        _latest_jpeg_version += 1


def get_latest_jpeg(last_seen_version):
    with _frame_lock:
        if _latest_jpeg is None:
            return None, last_seen_version
        if _latest_jpeg_version == last_seen_version:
            return None, last_seen_version
        return _latest_jpeg, _latest_jpeg_version


def push_selection(sel):
    global _pending_selection
    with _selection_lock:
        _pending_selection = sel


def pop_selection():
    global _pending_selection
    with _selection_lock:
        sel = _pending_selection
        _pending_selection = None
        return sel


# ─────────────────────────────────────────────────────────────────────────
# FLASK APP
# ─────────────────────────────────────────────────────────────────────────
from flask import Flask, Response, request, render_template_string

app = Flask(__name__)

PAGE_HTML = """
<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1, user-scalable=no">
<title>DeepSORT Tracker</title>
<style>
  html, body {
    margin: 0; padding: 0; background: #111; color: #ddd;
    font-family: sans-serif; overflow: hidden; height: 100%;
  }
  #wrap {
    position: relative;
    width: 100vw; height: 100vh;
    display: flex; align-items: center; justify-content: center;
  }
  #video {
    max-width: 100%; max-height: 100%;
    touch-action: none;
    user-select: none;
    -webkit-user-select: none;
  }
  #selbox {
    position: absolute;
    border: 2px dashed #00e5ff;
    display: none;
    pointer-events: none;
  }
  #hint {
    position: absolute; top: 8px; left: 8px;
    font-size: 13px; color: #aaa;
    background: rgba(0,0,0,0.4); padding: 4px 8px; border-radius: 4px;
  }
  #fps {
    position: absolute; top: 8px; right: 8px;
    font-size: 13px; color: #0f0;
    background: rgba(0,0,0,0.4); padding: 4px 8px; border-radius: 4px;
    font-family: monospace;
  }
</style>
</head>
<body>
<div id="wrap">
  <img id="video" src="/video">
  <div id="selbox"></div>
  <div id="hint">Auto-locks onto detected drone &nbsp;|&nbsp; Tap/drag = pick a different one</div>
  <div id="fps">-- FPS</div>
</div>
<script>
const fpsEl = document.getElementById('fps');
async function pollFps() {
  try {
    const res = await fetch('/fps');
    const data = await res.json();
    fpsEl.textContent = data.fps.toFixed(1) + ' FPS';
  } catch (e) {}
  setTimeout(pollFps, 1000);
}
pollFps();
</script>
<script>
const img = document.getElementById('video');
const selbox = document.getElementById('selbox');

let dragging = false;
let startX = 0, startY = 0;
let curX = 0, curY = 0;
const DRAG_THRESHOLD = 8;

function getPos(evt) {
  const rect = img.getBoundingClientRect();
  let clientX, clientY;
  if (evt.touches && evt.touches.length > 0) {
    clientX = evt.touches[0].clientX;
    clientY = evt.touches[0].clientY;
  } else if (evt.changedTouches && evt.changedTouches.length > 0) {
    clientX = evt.changedTouches[0].clientX;
    clientY = evt.changedTouches[0].clientY;
  } else {
    clientX = evt.clientX;
    clientY = evt.clientY;
  }
  const xOnEl = clientX - rect.left;
  const yOnEl = clientY - rect.top;
  const scaleX = img.naturalWidth / rect.width;
  const scaleY = img.naturalHeight / rect.height;
  return {
    x: Math.max(0, Math.min(img.naturalWidth, xOnEl * scaleX)),
    y: Math.max(0, Math.min(img.naturalHeight, yOnEl * scaleY)),
    clientX: clientX, clientY: clientY, rect: rect
  };
}

function showSelBox(p0, p1) {
  const x1 = Math.min(p0.clientX, p1.clientX);
  const y1 = Math.min(p0.clientY, p1.clientY);
  const w = Math.abs(p1.clientX - p0.clientX);
  const h = Math.abs(p1.clientY - p0.clientY);
  selbox.style.left = x1 + 'px';
  selbox.style.top = y1 + 'px';
  selbox.style.width = w + 'px';
  selbox.style.height = h + 'px';
  selbox.style.display = 'block';
}

function hideSelBox() {
  selbox.style.display = 'none';
}

function onDown(evt) {
  evt.preventDefault();
  const p = getPos(evt);
  dragging = true;
  startX = p.x; startY = p.y;
  curX = p.x; curY = p.y;
  window._startClient = {clientX: p.clientX, clientY: p.clientY};
}

function onMove(evt) {
  if (!dragging) return;
  evt.preventDefault();
  const p = getPos(evt);
  curX = p.x; curY = p.y;
  showSelBox(window._startClient, {clientX: p.clientX, clientY: p.clientY});
}

function onUp(evt) {
  if (!dragging) return;
  evt.preventDefault();
  dragging = false;
  hideSelBox();
  const p = getPos(evt);
  curX = p.x; curY = p.y;

  const dx = Math.abs(curX - startX);
  const dy = Math.abs(curY - startY);

  let payload;
  if (dx > DRAG_THRESHOLD || dy > DRAG_THRESHOLD) {
    payload = {
      type: 'drag',
      x1: Math.round(Math.min(startX, curX)),
      y1: Math.round(Math.min(startY, curY)),
      x2: Math.round(Math.max(startX, curX)),
      y2: Math.round(Math.max(startY, curY))
    };
  } else {
    payload = { type: 'click', x: Math.round(curX), y: Math.round(curY) };
  }

  fetch('/select', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify(payload)
  }).catch(err => console.error('select error', err));
}

img.addEventListener('mousedown', onDown);
img.addEventListener('mousemove', onMove);
window.addEventListener('mouseup', onUp);

img.addEventListener('touchstart', onDown, {passive: false});
img.addEventListener('touchmove', onMove, {passive: false});
img.addEventListener('touchend', onUp, {passive: false});
</script>
</body>
</html>
"""


@app.route("/")
def index():
    return render_template_string(PAGE_HTML)


@app.route("/video")
def video():
    def gen():
        last_version = 0
        last_sent = 0.0
        while not _shutdown.is_set():
            now = time.time()
            elapsed = now - last_sent
            if elapsed < STREAM_MIN_INTERVAL:
                time.sleep(STREAM_MIN_INTERVAL - elapsed)

            jpeg, last_version = get_latest_jpeg(last_version)
            if jpeg is None:
                time.sleep(0.005)
                continue

            last_sent = time.time()
            yield (b"--frame\r\n"
                   b"Content-Type: image/jpeg\r\n\r\n" + jpeg + b"\r\n")

    return Response(gen(),
                     mimetype="multipart/x-mixed-replace; boundary=frame")


@app.route("/fps")
def fps():
    return {"fps": round(get_current_fps(), 1)}


@app.route("/select", methods=["POST"])
def select():
    try:
        data = request.get_json(force=True, silent=False)
    except Exception:
        return {"ok": False, "error": "bad json"}, 400

    if not isinstance(data, dict) or "type" not in data:
        return {"ok": False, "error": "missing type"}, 400

    t = data.get("type")
    if t == "click":
        if "x" not in data or "y" not in data:
            return {"ok": False, "error": "missing x/y"}, 400
        sel = {"type": "click", "x": float(data["x"]), "y": float(data["y"])}
    elif t == "drag":
        needed = ("x1", "y1", "x2", "y2")
        if any(k not in data for k in needed):
            return {"ok": False, "error": "missing drag coords"}, 400
        sel = {
            "type": "drag",
            "x1": float(data["x1"]), "y1": float(data["y1"]),
            "x2": float(data["x2"]), "y2": float(data["y2"]),
        }
    else:
        return {"ok": False, "error": "unknown type"}, 400

    push_selection(sel)
    return {"ok": True}


def run_flask():
    app.run(host=FLASK_HOST, port=FLASK_PORT, threaded=True,
             debug=False, use_reloader=False)


# ─────────────────────────────────────────────────────────────────────────
# SELECTION -> BOX HELPERS
# ─────────────────────────────────────────────────────────────────────────
def auto_bbox_around_point(cx, cy, frame_w, frame_h, size=60):
    half = size // 2
    x1 = max(0, int(cx) - half)
    y1 = max(0, int(cy) - half)
    x2 = min(frame_w, int(cx) + half)
    y2 = min(frame_h, int(cy) + half)
    return (x1, y1, x2, y2)


def selection_to_box(sel, frame_w, frame_h):
    if sel["type"] == "click":
        return auto_bbox_around_point(sel["x"], sel["y"], frame_w, frame_h)
    else:
        x1 = max(0, min(frame_w, int(sel["x1"])))
        y1 = max(0, min(frame_h, int(sel["y1"])))
        x2 = max(0, min(frame_w, int(sel["x2"])))
        y2 = max(0, min(frame_h, int(sel["y2"])))
        if x2 - x1 < MIN_BOX_SIZE or y2 - y1 < MIN_BOX_SIZE:
            return None
        return (x1, y1, x2, y2)


# ─────────────────────────────────────────────────────────────────────────
# MAIN LOOP
# ─────────────────────────────────────────────────────────────────────────
def main():
    cap = open_camera()

    print("[DET] Initializing NPU detector (QNN/HTP)...")
    detector = Detector()

    tracker = DeepSortTracker(detector)
    print("[TRACKER] backend = phase1_qnn.bin (NPU) + DeepSORT")

    fps_times = collections.deque(maxlen=FPS_WINDOW)
    last_fps_log = time.time()

    encode_params = [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_QUALITY]

    print("[MAIN] Starting capture loop. Ctrl-C to stop.")

    try:
        while not _shutdown.is_set():
            t_frame_start = time.time()

            ok, frame = cap.read()
            if not ok or frame is None:
                print("[MAIN] WARNING: frame grab failed, retrying...")
                time.sleep(0.01)
                continue

            fh, fw = frame.shape[:2]

            # Manual override: user tapped/dragged to pick a SPECIFIC
            # detection (useful if more than one drone is in frame).
            sel = pop_selection()
            if sel is not None:
                box = selection_to_box(sel, fw, fh)
                if box is not None:
                    tracker.init(frame, box)

            # Auto-lock: runs every frame. If no target is locked yet,
            # grabs the first/highest-confidence drone the NPU detects --
            # no tap required. If a target IS locked, this just keeps
            # tracking it via DeepSort.
            box, locked = tracker.update(frame, auto_lock=True)

            if locked and box is not None:
                x1, y1, x2, y2 = box
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cx = (x1 + x2) // 2
                cy = (y1 + y2) // 2
                cv2.line(frame, (cx - 12, cy), (cx + 12, cy), (0, 255, 0), 1)
                cv2.line(frame, (cx, cy - 12), (cx, cy + 12), (0, 255, 0), 1)

            ok_enc, jbuf = cv2.imencode(".jpg", frame, encode_params)
            if ok_enc:
                push_frame_jpeg(jbuf.tobytes())

            t_frame_end = time.time()
            fps_times.append(t_frame_end - t_frame_start)

            now = time.time()
            if now - last_fps_log >= FPS_LOG_EVERY_SEC:
                if fps_times:
                    avg_dt = sum(fps_times) / len(fps_times)
                    fps_val = 1.0 / avg_dt if avg_dt > 0 else 0.0
                else:
                    fps_val = 0.0
                set_current_fps(fps_val)
                print(f"[FPS] {fps_val:.1f}  (locked={locked}  "
                      f"npu_ok={tracker.last_npu_ok})")
                last_fps_log = now

    except KeyboardInterrupt:
        print("\n[MAIN] Ctrl-C received, shutting down...")
    finally:
        _shutdown.set()
        cap.release()
        detector.close()
        if fps_times:
            avg_dt = sum(fps_times) / len(fps_times)
            final_fps = 1.0 / avg_dt if avg_dt > 0 else 0.0
        else:
            final_fps = 0.0
        print(f"[MAIN] Final average FPS: {final_fps:.1f}")
        print("[MAIN] Camera + NPU released. Bye.")


if __name__ == "__main__":
    flask_thread = threading.Thread(target=run_flask, daemon=True)
    flask_thread.start()
    print(f"[FLASK] Serving on http://{FLASK_HOST}:{FLASK_PORT}/")
    main()

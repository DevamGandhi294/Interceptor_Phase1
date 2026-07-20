"""
flask_stream.py  —  Flask MJPEG stream + click/drag object selection
======================================================================
Usage:
  from flask_stream import FrameBuffer, SelectionQueue, start_flask
  buf = FrameBuffer()
  sel = SelectionQueue()
  rot = start_flask(buf, sel)      # returns the shared RotationState
  buf.push(display_frame)          # every loop iteration

  # in main.py loop, each frame:
  new_sel = sel.pop()              # None, or {"type":"click","x":..,"y":..}
                                    #            or {"type":"drag","x1":..,"y1":..,"x2":..,"y2":..}
  angle = rot.get()                # 0, 90, 180, or 270 (clockwise)

Selection UI on the stream page:
  - Single click (no drag)  -> {"type":"click","x":X,"y":Y}
  - Click + drag > 8px      -> {"type":"drag","x1":..,"y1":..,"x2":..,"y2":..}
  Coordinates are translated from the on-screen <img> size back to the
  actual video frame resolution client-side, so it works at any zoom.

Rotation UI on the stream page:
  - CW / CCW buttons step the feed by 90° each click (0 -> 90 -> 180 -> 270).
  main.py applies the rotation to each frame right after it's read from
  the camera, so detection/tracking/HUD/BlackBox all see the rotated frame.

Open: http://<radxa-ip>:5000
"""

import threading
import time
import json
import cv2
from flask import Flask, Response, render_template_string, request, jsonify

# ── HTML page with click/drag capture ──────────────────────────────────────
HTML = """
<!DOCTYPE html>
<html>
<head>
  <title>Drone Tracker</title>
  <style>
    html,body { height:100%; }
    body { background:#111; color:#eee; font-family:monospace;
           display:flex; flex-direction:column; align-items:center;
           margin:0; padding:16px; user-select:none; }
    h1   { color:#0cf; margin:0 0 10px; font-size:1.3em; }
    #wrap{ position:relative; width:640px; max-width:100%; }
    img  { border:2px solid #0cf; border-radius:4px;
           width:100%; display:block; background:#000; cursor:crosshair; }
    #sel { position:absolute; border:2px dashed #0f8; background:rgba(0,255,136,0.15);
           display:none; pointer-events:none; }
    #hint{ color:#666; font-size:0.8em; margin-top:8px; text-align:center; }
    #status{ color:#0f8; font-size:0.8em; margin-top:4px; min-height:1.2em; }
    #rotate-row{ display:flex; gap:10px; align-items:center; margin-top:12px; }
    .rotate-btn{ background:#1a1a1a; color:#0cf; border:1px solid #0cf;
                 border-radius:4px; padding:8px 14px; font-family:monospace;
                 font-size:1.1em; cursor:pointer; }
    .rotate-btn:active{ background:#0cf; color:#111; }
    #rotate-label{ color:#888; font-size:0.8em; min-width:70px; text-align:center; }
  </style>
</head>
<body>
  <h1>🚁 Drone Tracker — Live</h1>
  <div id="wrap">
    <img id="stream" src="/video" alt="stream">
    <div id="sel"></div>
  </div>
  <p id="hint">Click = auto-select nearest object &nbsp;|&nbsp; Drag = manual box</p>
  <div id="rotate-row">
    <button class="rotate-btn" onclick="sendRotate('ccw')" title="Rotate counter-clockwise">⟲ CCW</button>
    <span id="rotate-label">0°</span>
    <button class="rotate-btn" onclick="sendRotate('cw')" title="Rotate clockwise">CW ⟳</button>
  </div>
  <p id="status">&nbsp;</p>
<script>
const img    = document.getElementById('stream');
const selBox = document.getElementById('sel');
const status = document.getElementById('status');
let dragging = false, sx=0, sy=0, ex=0, ey=0;

function toFrameCoords(clientX, clientY) {
  const rect = img.getBoundingClientRect();
  const scaleX = img.naturalWidth  / rect.width;
  const scaleY = img.naturalHeight / rect.height;
  const x = Math.round((clientX - rect.left) * scaleX);
  const y = Math.round((clientY - rect.top)  * scaleY);
  return [x, y];
}

img.addEventListener('mousedown', (e) => {
  dragging = true;
  sx = e.clientX; sy = e.clientY; ex = sx; ey = sy;
  selBox.style.display = 'block';
  updateSelBox();
});

window.addEventListener('mousemove', (e) => {
  if (!dragging) return;
  ex = e.clientX; ey = e.clientY;
  updateSelBox();
});

window.addEventListener('mouseup', (e) => {
  if (!dragging) return;
  dragging = false;
  ex = e.clientX; ey = e.clientY;
  selBox.style.display = 'none';

  const dx = Math.abs(ex - sx), dy = Math.abs(ey - sy);
  const rect = img.getBoundingClientRect();
  // ignore mouseup outside the image entirely
  if (ex < rect.left-20 || ex > rect.right+20 || ey < rect.top-20 || ey > rect.bottom+20) return;

  if (dx > 8 && dy > 8) {
    const [x1,y1] = toFrameCoords(Math.min(sx,ex), Math.min(sy,ey));
    const [x2,y2] = toFrameCoords(Math.max(sx,ex), Math.max(sy,ey));
    sendSelection({type:"drag", x1, y1, x2, y2});
  } else {
    const [x,y] = toFrameCoords(sx, sy);
    sendSelection({type:"click", x, y});
  }
});

function updateSelBox() {
  const rect = img.getBoundingClientRect();
  const x1 = Math.min(sx,ex), y1 = Math.min(sy,ey);
  const w  = Math.abs(ex-sx), h  = Math.abs(ey-sy);
  selBox.style.left   = (x1 - rect.left) + 'px';
  selBox.style.top    = (y1 - rect.top)  + 'px';
  selBox.style.width  = w + 'px';
  selBox.style.height = h + 'px';
}

function sendSelection(payload) {
  status.textContent = 'selecting…';
  fetch('/select', {
    method: 'POST',
    headers: {'Content-Type':'application/json'},
    body: JSON.stringify(payload)
  }).then(r => r.json()).then(d => {
    status.textContent = d.ok ? ('target set: ' + JSON.stringify(payload)) : 'selection failed';
    setTimeout(() => { status.textContent = '\\u00a0'; }, 2000);
  }).catch(() => { status.textContent = 'selection error'; });
}

const rotateLabel = document.getElementById('rotate-label');

function sendRotate(dir) {
  fetch('/rotate', {
    method: 'POST',
    headers: {'Content-Type':'application/json'},
    body: JSON.stringify({dir: dir})
  }).then(r => r.json()).then(d => {
    if (d.ok) rotateLabel.textContent = d.angle + '\\u00b0';
  }).catch(() => { status.textContent = 'rotate error'; });
}

// pick up the current rotation on page load (in case it was already set)
fetch('/rotate', {method: 'GET'}).then(r => r.json()).then(d => {
  if (d.ok) rotateLabel.textContent = d.angle + '\\u00b0';
}).catch(() => {});
</script>
</body>
</html>
"""


class FrameBuffer:
    """Thread-safe single-frame buffer with a version counter."""
    def __init__(self):
        self._frame   = None
        self._version = 0
        self._lock    = threading.Lock()

    def push(self, frame):
        if frame is None:
            return
        with self._lock:
            self._frame   = frame.copy()
            self._version += 1

    def get_jpeg(self, last_version, quality=80):
        with self._lock:
            if self._frame is None or self._version == last_version:
                return None, last_version
            f, ver = self._frame, self._version
        ok, buf = cv2.imencode('.jpg', f, [cv2.IMWRITE_JPEG_QUALITY, quality])
        if not ok:
            return None, last_version
        return buf.tobytes(), ver


class SelectionQueue:
    """
    Thread-safe single-slot mailbox for the latest click/drag selection
    from the browser. main.py calls pop() once per frame; returns None if
    nothing new since the last pop.
    """
    def __init__(self):
        self._sel  = None
        self._lock = threading.Lock()

    def push(self, sel):
        with self._lock:
            self._sel = sel

    def pop(self):
        with self._lock:
            s = self._sel
            self._sel = None
            return s


class RotationState:
    """
    Thread-safe rotation angle in degrees, clockwise: 0, 90, 180, or 270.
    Read every frame by main.py (get()); updated by the CW/CCW buttons
    on the stream page via the /rotate route.
    """
    def __init__(self):
        self._angle = 0
        self._lock  = threading.Lock()

    def rotate_cw(self):
        with self._lock:
            self._angle = (self._angle + 90) % 360
            return self._angle

    def rotate_ccw(self):
        with self._lock:
            self._angle = (self._angle - 90) % 360
            return self._angle

    def get(self):
        with self._lock:
            return self._angle


def _make_app(buf: FrameBuffer, sel_queue: SelectionQueue, rot_state: "RotationState" = None):
    app = Flask(__name__)
    if rot_state is None:
        rot_state = RotationState()

    @app.route('/')
    def index():
        return render_template_string(HTML)

    @app.route('/video')
    def video():
        def generate():
            last_ver   = -1
            frame_time = 1.0 / 30.0
            while True:
                jpeg, last_ver = buf.get_jpeg(last_ver)
                if jpeg is not None:
                    yield (b'--frame\r\n'
                           b'Content-Type: image/jpeg\r\n'
                           b'Content-Length: ' + str(len(jpeg)).encode() +
                           b'\r\n\r\n' + jpeg + b'\r\n')
                    time.sleep(frame_time)
                else:
                    time.sleep(0.01)
        return Response(generate(),
                        mimetype='multipart/x-mixed-replace; boundary=frame')

    @app.route('/select', methods=['POST'])
    def select():
        try:
            data = request.get_json(force=True)
        except Exception:
            return jsonify({"ok": False, "error": "bad json"}), 400

        sel_type = data.get("type")
        if sel_type == "click":
            x, y = data.get("x"), data.get("y")
            if x is None or y is None:
                return jsonify({"ok": False, "error": "missing x/y"}), 400
            sel_queue.push({"type": "click", "x": int(x), "y": int(y)})
            print(f"[SELECT] click @ ({x},{y})")
            return jsonify({"ok": True})

        elif sel_type == "drag":
            x1, y1 = data.get("x1"), data.get("y1")
            x2, y2 = data.get("x2"), data.get("y2")
            if None in (x1, y1, x2, y2):
                return jsonify({"ok": False, "error": "missing coords"}), 400
            sel_queue.push({"type": "drag",
                            "x1": int(x1), "y1": int(y1),
                            "x2": int(x2), "y2": int(y2)})
            print(f"[SELECT] drag box ({x1},{y1})-({x2},{y2})")
            return jsonify({"ok": True})

        return jsonify({"ok": False, "error": "unknown type"}), 400

    @app.route('/rotate', methods=['GET', 'POST'])
    def rotate():
        if request.method == 'GET':
            return jsonify({"ok": True, "angle": rot_state.get()})

        try:
            data = request.get_json(force=True)
        except Exception:
            return jsonify({"ok": False, "error": "bad json"}), 400

        direction = data.get("dir")
        if direction == "cw":
            angle = rot_state.rotate_cw()
        elif direction == "ccw":
            angle = rot_state.rotate_ccw()
        else:
            return jsonify({"ok": False, "error": "unknown dir"}), 400

        print(f"[ROTATE] -> {angle}°")
        return jsonify({"ok": True, "angle": angle})

    return app


def start_flask(buf: FrameBuffer, sel_queue: SelectionQueue,
                host="0.0.0.0", port=5000, rot_state: "RotationState" = None):
    """
    Returns the RotationState instance in use (the one passed in, or a
    freshly created one if none was given) so main.py can poll
    rot_state.get() each frame to know the current CW rotation angle.
    """
    if rot_state is None:
        rot_state = RotationState()

    app = _make_app(buf, sel_queue, rot_state)

    def _run():
        import logging
        logging.getLogger('werkzeug').setLevel(logging.ERROR)
        app.run(host=host, port=port, threaded=True, use_reloader=False)

    t = threading.Thread(target=_run, daemon=True)
    t.start()
    print(f"[FLASK] Stream started → http://{host}:{port}")
    print(f"[FLASK] Open on laptop: http://<radxa-ip>:{port}")
    print(f"[FLASK] Click or drag on the video to select a target")
    print(f"[FLASK] Use the CW/CCW buttons on the page to rotate the feed")

    return rot_state

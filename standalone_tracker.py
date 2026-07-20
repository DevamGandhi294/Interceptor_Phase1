"""
standalone_tracker.py — Headless Radxa Dragon Q6A drone/object tracker
with a Flask touch-to-track web UI.

THREE-TIER PIPELINE
═══════════════════
Tier 1 — NanoTrack (or CSRT fallback)
    Active whenever a target is locked. Runs every frame.

Tier 2 — YOLO (NPU, via detection.py / qai_appbuilder)
    Activates whenever there is no locked target — i.e. on IDLE (no
    target has ever been locked / user hasn't tapped) AND whenever
    NanoTrack loses the target.
    Scans full frame for a drone bbox candidate.
    Does NOT immediately re-seed. Passes candidate to Tier 3.

Tier 3 — Re-ID (OSNet-0.25 via torchreid, or histogram fallback)
    Triggered ONCE per YOLO candidate.
    Compares candidate crop against saved template embeddings.
    MATCH  → re-seed NanoTrack on the candidate bbox  → back to Tier 1
    NO MATCH → discard candidate, YOLO keeps scanning

Flow diagram:
  [IDLE] ──── YOLO auto-scan ────→ [YOLO SCAN]
    ↑                                   ↓ found candidate
    │                             [RE-ID CHECK]
    │                                   │
    │                    (no templates yet → auto-accept)
    │                                   ↓ match
    └────────────────────────── [NANOTRACK LIVE]
                                        │
                                 tracker lost
                                        ↓
                                  [YOLO SCAN] (loop continues)

Templates are collected during NANOTRACK LIVE (every TEMPLATE_SAVE_EVERY
frames, best quality crop wins). When Re-ID has no templates yet it auto-
accepts the first YOLO candidate without verification — this is what lets
YOLO auto-lock onto a drone from a cold start (IDLE) with no user tap.

A user tap/drag still always overrides whatever the pipeline is doing:
it resets templates and immediately seeds NanoTrack on the tapped box.

Small top-right "TARGET" picture-in-picture window shows a zoomed
crop of whatever bbox is currently locked/candidate, so you can visually
confirm what the pipeline is tracking at a glance.

Usage:
    python3 standalone_tracker.py
    Open http://<board-ip>:8000/
"""

import os
import sys
import cv2
import time
import json
import threading
import collections
import numpy as np

# ─────────────────────────────────────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────────────────────────────────────
WIDTH  = 640
HEIGHT = 480
CAMERA_INDEX_FALLBACK = 0

# NanoTrack models
BACKBONE_PATH = "models/nanotrack_backbone_sim.onnx"
NECKHEAD_PATH = "models/nanotrack_head_sim.onnx"

# Re-ID
REID_SIMILARITY_THR   = 0.55   # cosine sim threshold for same-target
TEMPLATE_SAVE_EVERY   = 15     # save a template every N frames while tracking
TEMPLATE_MAX          = 6      # keep best N templates
TEMPLATE_MIN_SIZE     = 16     # ignore crops smaller than this (px, both axes)

# Tracker
MIN_BOX_SIZE = 8
LOST_PATIENCE = 3  # frames NanoTrack can return None before we call it truly lost

# YOLO auto-scan (IDLE) throttling — full-frame NPU inference every frame
# can be wasteful if nothing has ever been locked; you can slow this down.
IDLE_SCAN_EVERY = 1   # run YOLO every frame while IDLE (set >1 to throttle)

# Streaming
JPEG_QUALITY      = 80
STREAM_MAX_FPS    = 30
STREAM_MIN_INTERVAL = 1.0 / STREAM_MAX_FPS

FLASK_HOST = "0.0.0.0"
FLASK_PORT = 8000

FPS_LOG_EVERY_SEC = 2.0
FPS_WINDOW = 30

UPLOAD_FOLDER = "uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

TARGET_FPS = 30
GST_PIPELINE = (
    "libcamerasrc ! "
    f"video/x-raw,width={WIDTH},height={HEIGHT},framerate={TARGET_FPS}/1 ! "
    "videoconvert ! "
    "video/x-raw,format=BGR ! "
    "appsink drop=true max-buffers=1 sync=false"
)

# Target chip (PIP) window — smaller, top-right corner
CHIP_SIZE   = 100   # px, square PIP window (was 160)
CHIP_MARGIN = 10
CHIP_BORDER = 2


# ─────────────────────────────────────────────────────────────────────────────
# STATE ENUM
# ─────────────────────────────────────────────────────────────────────────────
class State:
    IDLE         = "IDLE"
    NANOTRACK    = "NANOTRACK LIVE"
    YOLO_SCAN    = "YOLO SCAN"
    REID_CHECK   = "RE-ID CHECK"


# ─────────────────────────────────────────────────────────────────────────────
# CAMERA / VIDEO
# ─────────────────────────────────────────────────────────────────────────────
def open_camera():
    cap = cv2.VideoCapture(GST_PIPELINE, cv2.CAP_GSTREAMER)
    if cap.isOpened():
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        print(f"[CAM] CSI via GStreamer ({WIDTH}x{HEIGHT})")
        return cap
    print(f"[CAM] GStreamer failed — fallback to index {CAMERA_INDEX_FALLBACK}")
    cap = cv2.VideoCapture(CAMERA_INDEX_FALLBACK)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, HEIGHT)
    if not cap.isOpened():
        print("[CAM] ERROR: no camera found"); sys.exit(1)
    return cap


def open_video(path):
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        print(f"[VIDEO] ERROR: cannot open {path}"); return None
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    print(f"[VIDEO] {path} — {w}x{h} @ {fps:.1f} fps")
    return cap


# ─────────────────────────────────────────────────────────────────────────────
# TIER 1 — NanoTrack / CSRT WRAPPER
# ─────────────────────────────────────────────────────────────────────────────
def _build_tracker(use_nano):
    if use_nano:
        p = cv2.TrackerNano_Params()
        p.backbone = BACKBONE_PATH
        p.neckhead = NECKHEAD_PATH
        return cv2.TrackerNano_create(p)
    return cv2.TrackerCSRT_create()


def verify_nano_assets():
    if not hasattr(cv2, "TrackerNano_create"):
        print("[NANO] TrackerNano_create not found — using CSRT"); return False
    for p in (BACKBONE_PATH, NECKHEAD_PATH):
        if not os.path.isfile(p) or os.path.getsize(p) == 0:
            print(f"[NANO] Missing/empty: {p} — using CSRT"); return False
    print("[NANO] NanoTrack assets OK"); return True


class NanoWrapper:
    """Thin stateful wrapper. Tracks one target, returns box or None."""

    def __init__(self, use_nano):
        self._use_nano = use_nano
        self._trk = None
        self._miss = 0            # consecutive lost frames
        self._last_box = None

    def init(self, frame, box_xyxy):
        x1, y1, x2, y2 = box_xyxy
        w, h = x2 - x1, y2 - y1
        if w < MIN_BOX_SIZE or h < MIN_BOX_SIZE:
            return False
        self._trk = _build_tracker(self._use_nano)
        self._trk.init(frame, (int(x1), int(y1), int(w), int(h)))
        self._miss = 0
        self._last_box = (int(x1), int(y1), int(x2), int(y2))
        return True

    def update(self, frame):
        """Returns (x1,y1,x2,y2) or None."""
        if self._trk is None:
            return None
        ok, rect = self._trk.update(frame)
        if not ok:
            self._miss += 1
            return None if self._miss >= LOST_PATIENCE else self._last_box
        x, y, w, h = rect
        self._last_box = (int(x), int(y), int(x + w), int(y + h))
        self._miss = 0
        return self._last_box

    def reset(self):
        self._trk = None
        self._miss = 0
        self._last_box = None


# ─────────────────────────────────────────────────────────────────────────────
# TIER 2 — YOLO DETECTOR (NPU, via detection.py)
# ─────────────────────────────────────────────────────────────────────────────
# detection.py exposes:
#     Detector()                -> loads phase1_qnn.bin on the NPU (QNN/HTP)
#     Detector.run(frame)       -> [(x1, y1, x2, y2, score, cls_id), ...]
#     Detector.npu_ok           -> bool, True after a successful inference
#     Detector.close()          -> releases the NPU context cleanly
try:
    from detection import Detector as NPUDetector
    _DETECTION_MODULE_OK = True
except Exception as e:
    print(f"[YOLO] Could not import detection.py: {e} — Tier 2 disabled")
    NPUDetector = None
    _DETECTION_MODULE_OK = False


class YOLODetector:
    """
    Thin adapter around detection.Detector so the rest of this file
    (state machine, HUD, etc.) doesn't need to know it's NPU-backed.
    Keeps the same interface the old ONNX/CPU YOLODetector had:
        .available            -> bool
        .detect(frame)        -> [(x1, y1, x2, y2, conf), ...] best-first
    """

    def __init__(self):
        self._det = None
        if not _DETECTION_MODULE_OK:
            return
        try:
            self._det = NPUDetector()
            print("[YOLO] NPU detector (detection.py) loaded")
        except Exception as e:
            print(f"[YOLO] Failed to init NPU detector: {e} — Tier 2 disabled")
            self._det = None

    @property
    def available(self):
        return self._det is not None

    @property
    def npu_ok(self):
        return self._det is not None and getattr(self._det, "npu_ok", False)

    def detect(self, frame):
        """
        Returns list of (x1, y1, x2, y2, conf) in frame coords, best-first.
        """
        if not self.available:
            return []
        try:
            dets = self._det.run(frame)  # [(x1,y1,x2,y2,score,cls_id), ...]
        except Exception as e:
            print(f"[YOLO] NPU inference error: {e}")
            return []
        if not dets:
            return []
        results = [(d[0], d[1], d[2], d[3], d[4]) for d in dets]
        results.sort(key=lambda r: r[4], reverse=True)
        return results

    def close(self):
        if self._det is not None:
            try:
                self._det.close()
            except Exception:
                pass
            self._det = None


# ─────────────────────────────────────────────────────────────────────────────
# TIER 3 — RE-ID ENCODER + TEMPLATE BANK
# ─────────────────────────────────────────────────────────────────────────────
try:
    import torchreid
    import torch
    import torch.nn.functional as TF
    _TORCHREID_OK = True
except ImportError:
    _TORCHREID_OK = False


class _OSNetEncoder:
    INPUT_SIZE = (128, 256)   # (W, H)

    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"[ReID] Loading OSNet-0.25 on {self.device} ...")
        self.model = torchreid.models.build_model(
            name="osnet_x0_25", num_classes=1, pretrained=True)
        self.model.eval().to(self.device)
        self.mean = torch.tensor([0.485, 0.456, 0.406],
                                 device=self.device).view(1, 3, 1, 1)
        self.std  = torch.tensor([0.229, 0.224, 0.225],
                                 device=self.device).view(1, 3, 1, 1)
        print("[ReID] OSNet-0.25 ready")

    def encode(self, crop_bgr):
        img = cv2.resize(crop_bgr, self.INPUT_SIZE)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        t   = torch.from_numpy(img).permute(2, 0, 1).unsqueeze(0).to(self.device)
        t   = (t - self.mean) / self.std
        with torch.no_grad():
            feat = self.model(t)
            feat = TF.normalize(feat, p=2, dim=1)
        return feat.squeeze(0).cpu().numpy().astype(np.float32)


class _HistEncoder:
    """No-dependency fallback: colour histogram as feature vector."""
    def encode(self, crop_bgr):
        img  = cv2.resize(crop_bgr, (64, 64))
        hist = []
        for ch in range(3):
            h = cv2.calcHist([img], [ch], None, [64], [0, 256])
            hist.append(h.flatten())
        vec  = np.concatenate(hist).astype(np.float32)
        norm = np.linalg.norm(vec)
        return vec / norm if norm > 0 else vec


class ReIDEncoder:
    def __init__(self):
        if _TORCHREID_OK:
            self._enc = _OSNetEncoder()
        else:
            print("[ReID] torchreid not found — histogram fallback "
                  "(run: pip install torchreid)")
            self._enc = _HistEncoder()

    def encode(self, frame_bgr, box_xyxy):
        x1, y1, x2, y2 = (int(v) for v in box_xyxy)
        fh, fw = frame_bgr.shape[:2]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(fw, x2), min(fh, y2)
        if (x2 - x1) < TEMPLATE_MIN_SIZE or (y2 - y1) < TEMPLATE_MIN_SIZE:
            return None
        crop = frame_bgr[y1:y2, x1:x2]
        try:
            return self._enc.encode(crop)
        except Exception as e:
            print(f"[ReID] encode error: {e}")
            return None

    @staticmethod
    def similarity(vec_a, vec_b):
        if vec_a is None or vec_b is None:
            return 0.0
        a = vec_a / (np.linalg.norm(vec_a) + 1e-9)
        b = vec_b / (np.linalg.norm(vec_b) + 1e-9)
        return float(np.dot(a, b))


class TemplateBank:
    """
    Stores up to TEMPLATE_MAX feature vectors collected while tracking.
    Sharpness (Laplacian variance) is used to keep only the best crops.
    """

    def __init__(self, encoder: ReIDEncoder):
        self._enc   = encoder
        self._vecs  = []    # list of (sharpness, np.ndarray)

    def try_save(self, frame_bgr, box_xyxy):
        """Call every TEMPLATE_SAVE_EVERY frames during Tier 1 tracking."""
        x1, y1, x2, y2 = (int(v) for v in box_xyxy)
        fh, fw = frame_bgr.shape[:2]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(fw, x2), min(fh, y2)
        if (x2 - x1) < TEMPLATE_MIN_SIZE or (y2 - y1) < TEMPLATE_MIN_SIZE:
            return
        crop   = frame_bgr[y1:y2, x1:x2]
        gray   = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        sharp  = cv2.Laplacian(gray, cv2.CV_64F).var()
        vec    = self._enc.encode(frame_bgr, box_xyxy)
        if vec is None:
            return
        self._vecs.append((sharp, vec))
        self._vecs.sort(key=lambda x: x[0], reverse=True)
        if len(self._vecs) > TEMPLATE_MAX:
            self._vecs = self._vecs[:TEMPLATE_MAX]

    def verify(self, frame_bgr, box_xyxy):
        """
        Check if the candidate bbox matches our saved templates.
        Returns (True, best_sim) if match, (False, best_sim) if not.
        If no templates yet → auto-accept (returns True, 1.0).
        """
        if not self._vecs:
            # No templates collected yet — accept without question
            return True, 1.0
        cand_vec = self._enc.encode(frame_bgr, box_xyxy)
        if cand_vec is None:
            return False, 0.0
        sims = [ReIDEncoder.similarity(cand_vec, v) for _, v in self._vecs]
        best = max(sims)
        print(f"[ReID] verify: best={best:.3f} avg={sum(sims)/len(sims):.3f} "
              f"thr={REID_SIMILARITY_THR} → "
              f"{'SAME' if best >= REID_SIMILARITY_THR else 'DIFFERENT'}")
        return best >= REID_SIMILARITY_THR, best

    def reset(self):
        self._vecs = []

    @property
    def has_templates(self):
        return len(self._vecs) > 0

    @property
    def count(self):
        return len(self._vecs)


# ─────────────────────────────────────────────────────────────────────────────
# SHARED STATE (cross-thread)
# ─────────────────────────────────────────────────────────────────────────────
_frame_lock = threading.Lock()
_latest_jpeg = None
_latest_jpeg_version = 0

_selection_lock = threading.Lock()
_pending_selection = None

_fps_lock = threading.Lock()
_current_fps = 0.0

_source_lock = threading.Lock()
_pending_source = None

_algo_lock = threading.Lock()
_current_algo = State.IDLE

_status_lock = threading.Lock()
_current_status = "live camera"

_shutdown = threading.Event()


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


def push_source(src):
    global _pending_source
    with _source_lock:
        _pending_source = src


def pop_source():
    global _pending_source
    with _source_lock:
        src = _pending_source
        _pending_source = None
        return src


def set_algo(s):
    with _algo_lock:
        global _current_algo
        _current_algo = s


def get_algo():
    with _algo_lock:
        return _current_algo


def set_fps(fps):
    global _current_fps
    with _fps_lock:
        _current_fps = fps


def get_fps():
    with _fps_lock:
        return _current_fps


def set_status(s):
    global _current_status
    with _status_lock:
        _current_status = s


def get_status():
    with _status_lock:
        return _current_status


# ─────────────────────────────────────────────────────────────────────────────
# SELECTION → BOX
# ─────────────────────────────────────────────────────────────────────────────
def auto_bbox_around_point(cx, cy, fw, fh, size=60):
    half = size // 2
    return (max(0, int(cx) - half), max(0, int(cy) - half),
            min(fw, int(cx) + half), min(fh, int(cy) + half))


def selection_to_box(sel, fw, fh):
    if sel["type"] == "click":
        return auto_bbox_around_point(sel["x"], sel["y"], fw, fh)
    x1 = max(0, min(fw, int(sel["x1"])))
    y1 = max(0, min(fh, int(sel["y1"])))
    x2 = max(0, min(fw, int(sel["x2"])))
    y2 = max(0, min(fh, int(sel["y2"])))
    if x2 - x1 < MIN_BOX_SIZE or y2 - y1 < MIN_BOX_SIZE:
        return None
    return (x1, y1, x2, y2)


# ─────────────────────────────────────────────────────────────────────────────
# FLASK WEB UI
# ─────────────────────────────────────────────────────────────────────────────
from flask import Flask, Response, request, render_template_string

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 500 * 1024 * 1024

PAGE_HTML = """
<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1, user-scalable=no">
<title>Phase1 Tracker</title>
<style>
  html, body { margin:0; padding:0; background:#111; color:#ddd;
    font-family:sans-serif; overflow:hidden; height:100%; }
  #wrap { position:relative; width:100vw; height:100vh;
    display:flex; align-items:center; justify-content:center; }
  #video { max-width:100%; max-height:100%;
    touch-action:none; user-select:none; -webkit-user-select:none; }
  #selbox { position:absolute; border:2px dashed #00e5ff;
    display:none; pointer-events:none; }
  #hint { position:absolute; top:8px; left:8px; font-size:13px; color:#aaa;
    background:rgba(0,0,0,.5); padding:4px 8px; border-radius:4px; }
  #fps  { position:absolute; top:8px; right:8px; font-size:13px; color:#0f0;
    background:rgba(0,0,0,.5); padding:4px 8px; border-radius:4px;
    font-family:monospace; }
  #algo { position:absolute; top:36px; right:8px; font-size:12px;
    background:rgba(0,0,0,.6); padding:3px 8px; border-radius:4px;
    font-family:monospace; }
  #toolbar { position:absolute; bottom:12px; left:50%; transform:translateX(-50%);
    display:flex; gap:8px; align-items:center;
    background:rgba(0,0,0,.6); padding:8px 14px; border-radius:8px; }
  #toolbar button { background:#222; color:#ddd; border:1px solid #444;
    padding:6px 14px; border-radius:5px; font-size:13px;
    cursor:pointer; white-space:nowrap; }
  #toolbar button:hover { background:#333; }
  #toolbar button.active { border-color:#00e5ff; color:#00e5ff; }
  #src-label { font-size:12px; color:#888; max-width:160px;
    overflow:hidden; text-overflow:ellipsis; white-space:nowrap; }
  #upload-input { display:none; }
  #up-overlay { display:none; position:absolute; inset:0;
    background:rgba(0,0,0,.7); align-items:center;
    justify-content:center; flex-direction:column; gap:12px;
    font-size:15px; color:#ddd; }
  #up-overlay.show { display:flex; }
  #up-bar-wrap { width:260px; height:6px; background:#333;
    border-radius:3px; overflow:hidden; }
  #up-bar { height:100%; width:0%; background:#00e5ff;
    transition:width .1s; }
</style>
</head>
<body>
<div id="wrap">
  <img id="video" src="/video">
  <div id="selbox"></div>
  <div id="hint">Tap = select &nbsp;|&nbsp; Drag = box</div>
  <div id="fps">-- FPS</div>
  <div id="algo" style="color:#aaa">IDLE</div>

  <div id="toolbar">
    <button id="btn-cam" class="active" onclick="switchCamera()">&#128247; Live Camera</button>
    <button id="btn-up"  onclick="triggerUpload()">&#128190; Upload Video</button>
    <span   id="src-label">live camera</span>
    <input  type="file" id="upload-input" accept="video/*"
            onchange="doUpload(this)">
  </div>

  <div id="up-overlay">
    <div id="up-msg">Uploading…</div>
    <div id="up-bar-wrap"><div id="up-bar"></div></div>
  </div>
</div>
<script>
// ── FPS + algo state poll ──────────────────────────────────────────────
const fpsEl  = document.getElementById('fps');
const algoEl = document.getElementById('algo');
const ALGO_COLORS = {
  'IDLE':          '#888',
  'NANOTRACK LIVE':'#0f0',
  'YOLO SCAN':     '#ff0',
  'RE-ID CHECK':   '#0ff',
};
async function pollState() {
  try {
    const r = await fetch('/state');
    const d = await r.json();
    fpsEl.textContent  = d.fps.toFixed(1) + ' FPS';
    algoEl.textContent = d.algo;
    algoEl.style.color = ALGO_COLORS[d.algo] || '#ddd';
  } catch(e) {}
  setTimeout(pollState, 700);
}
pollState();

// ── source poll ────────────────────────────────────────────────────────
const srcLabel = document.getElementById('src-label');
const btnCam   = document.getElementById('btn-cam');
const btnUp    = document.getElementById('btn-up');
async function pollStatus() {
  try {
    const r = await fetch('/status');
    const d = await r.json();
    srcLabel.textContent = d.source;
    if (d.source === 'live camera') {
      btnCam.classList.add('active'); btnUp.classList.remove('active');
    } else {
      btnUp.classList.add('active'); btnCam.classList.remove('active');
    }
  } catch(e) {}
  setTimeout(pollStatus, 2000);
}
pollStatus();

function triggerUpload() { document.getElementById('upload-input').click(); }
function switchCamera() {
  fetch('/switch_camera', {method:'POST'}).catch(console.error);
}

function doUpload(input) {
  if (!input.files || !input.files[0]) return;
  const file = input.files[0];
  const ov   = document.getElementById('up-overlay');
  const bar  = document.getElementById('up-bar');
  const msg  = document.getElementById('up-msg');
  ov.classList.add('show'); bar.style.width='0%';
  msg.textContent = 'Uploading ' + file.name + '…';
  const fd = new FormData(); fd.append('video', file);
  const xhr = new XMLHttpRequest();
  xhr.open('POST', '/upload_video');
  xhr.upload.addEventListener('progress', e => {
    if (e.lengthComputable) {
      const p = (e.loaded/e.total*100).toFixed(0);
      bar.style.width = p + '%';
      msg.textContent = 'Uploading ' + file.name + '… ' + p + '%';
    }
  });
  xhr.addEventListener('load', () => {
    ov.classList.remove('show'); input.value = '';
    const r = JSON.parse(xhr.responseText);
    if (!r.ok) alert('Upload failed: ' + (r.error || 'unknown'));
  });
  xhr.addEventListener('error', () => {
    ov.classList.remove('show'); input.value = '';
    alert('Upload failed (network error)');
  });
  xhr.send(fd);
}
</script>
<script>
// ── tap / drag to select ───────────────────────────────────────────────
const img    = document.getElementById('video');
const selbox = document.getElementById('selbox');
let drag=false, startX=0, startY=0, curX=0, curY=0;
const DRAG_THR = 8;

function getPos(e) {
  const rect = img.getBoundingClientRect();
  let cx, cy;
  if (e.touches && e.touches.length)          { cx=e.touches[0].clientX;        cy=e.touches[0].clientY; }
  else if (e.changedTouches && e.changedTouches.length) { cx=e.changedTouches[0].clientX; cy=e.changedTouches[0].clientY; }
  else { cx=e.clientX; cy=e.clientY; }
  const sx = img.naturalWidth  / rect.width;
  const sy = img.naturalHeight / rect.height;
  return { x: Math.max(0, Math.min(img.naturalWidth,  (cx-rect.left)*sx)),
           y: Math.max(0, Math.min(img.naturalHeight, (cy-rect.top)*sy)),
           cx, cy };
}

function showBox(p0,p1) {
  const x1=Math.min(p0.cx,p1.cx), y1=Math.min(p0.cy,p1.cy);
  selbox.style.cssText = `left:${x1}px;top:${y1}px;`
    + `width:${Math.abs(p1.cx-p0.cx)}px;height:${Math.abs(p1.cy-p0.cy)}px;display:block`;
}

function onDown(e) { e.preventDefault(); const p=getPos(e); drag=true;
  startX=p.x; startY=p.y; curX=p.x; curY=p.y; window._sp={cx:p.cx,cy:p.cy}; }
function onMove(e) { if(!drag)return; e.preventDefault(); const p=getPos(e);
  curX=p.x; curY=p.y; showBox(window._sp,{cx:p.cx,cy:p.cy}); }
function onUp(e) {
  if(!drag)return; e.preventDefault(); drag=false;
  selbox.style.display='none';
  const p=getPos(e); curX=p.x; curY=p.y;
  const dx=Math.abs(curX-startX), dy=Math.abs(curY-startY);
  const payload = (dx>DRAG_THR||dy>DRAG_THR) ? {
    type:'drag',
    x1:Math.round(Math.min(startX,curX)), y1:Math.round(Math.min(startY,curY)),
    x2:Math.round(Math.max(startX,curX)), y2:Math.round(Math.max(startY,curY))
  } : { type:'click', x:Math.round(curX), y:Math.round(curY) };
  fetch('/select',{method:'POST',headers:{'Content-Type':'application/json'},
    body:JSON.stringify(payload)}).catch(console.error);
}
img.addEventListener('mousedown',onDown);
img.addEventListener('mousemove',onMove);
window.addEventListener('mouseup',onUp);
img.addEventListener('touchstart',onDown,{passive:false});
img.addEventListener('touchmove', onMove, {passive:false});
img.addEventListener('touchend',  onUp,   {passive:false});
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
        last_v = 0; last_t = 0.0
        while not _shutdown.is_set():
            now = time.time()
            gap = now - last_t
            if gap < STREAM_MIN_INTERVAL:
                time.sleep(STREAM_MIN_INTERVAL - gap)
            jpeg, last_v = get_latest_jpeg(last_v)
            if jpeg is None:
                time.sleep(0.005); continue
            last_t = time.time()
            yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpeg + b"\r\n"
    return Response(gen(), mimetype="multipart/x-mixed-replace; boundary=frame")


@app.route("/state")
def state():
    return {"fps": round(get_fps(), 1), "algo": get_algo()}


@app.route("/status")
def status():
    return {"source": get_status()}


@app.route("/select", methods=["POST"])
def select():
    try:
        data = request.get_json(force=True, silent=False)
    except Exception:
        return {"ok": False, "error": "bad json"}, 400
    t = data.get("type")
    if t == "click":
        if "x" not in data or "y" not in data:
            return {"ok": False, "error": "missing x/y"}, 400
        push_selection({"type": "click", "x": float(data["x"]), "y": float(data["y"])})
    elif t == "drag":
        for k in ("x1", "y1", "x2", "y2"):
            if k not in data: return {"ok": False, "error": f"missing {k}"}, 400
        push_selection({"type": "drag",
            "x1": float(data["x1"]), "y1": float(data["y1"]),
            "x2": float(data["x2"]), "y2": float(data["y2"])})
    else:
        return {"ok": False, "error": "unknown type"}, 400
    return {"ok": True}


@app.route("/upload_video", methods=["POST"])
def upload_video():
    if "video" not in request.files:
        return {"ok": False, "error": "no video field"}, 400
    f = request.files["video"]
    if not f.filename:
        return {"ok": False, "error": "empty filename"}, 400
    safe = f"{int(time.time())}_{os.path.basename(f.filename)}"
    path = os.path.abspath(os.path.join(UPLOAD_FOLDER, safe))
    f.save(path)
    print(f"[UPLOAD] Saved to {path}")
    push_source(path)
    set_status(os.path.basename(f.filename))
    return {"ok": True}


@app.route("/switch_camera", methods=["POST"])
def switch_camera():
    push_source("camera")
    set_status("live camera")
    return {"ok": True}


def run_flask():
    app.run(host=FLASK_HOST, port=FLASK_PORT,
            threaded=True, debug=False, use_reloader=False)


# ─────────────────────────────────────────────────────────────────────────────
# DRAW HELPERS
# ─────────────────────────────────────────────────────────────────────────────
_ALGO_COLORS = {
    State.IDLE:      (100, 100, 100),
    State.NANOTRACK: (0,   255, 0),
    State.YOLO_SCAN: (0,   220, 255),
    State.REID_CHECK:(255, 200, 0),
}


def draw_box(frame, box, state):
    x1, y1, x2, y2 = box
    col = _ALGO_COLORS.get(state, (0, 255, 0))
    cv2.rectangle(frame, (x1, y1), (x2, y2), col, 2)
    cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
    cv2.line(frame, (cx - 14, cy), (cx + 14, cy), col, 1)
    cv2.line(frame, (cx, cy - 14), (cx, cy + 14), col, 1)


def draw_hud(frame, state_str, templates, is_video):
    src  = "VIDEO" if is_video else "CAM"
    tpl  = f"T:{templates}"
    h, w = frame.shape[:2]

    # top-left: source tag (chip now lives top-RIGHT, so top-left is free)
    cv2.putText(frame, src, (8, 22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                (0, 200, 255) if is_video else (180, 180, 180), 1, cv2.LINE_AA)

    # bottom-left: algo state
    col = _ALGO_COLORS.get(state_str, (180, 180, 180))
    cv2.putText(frame, f"[{state_str}]  {tpl}", (6, h - 8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1, cv2.LINE_AA)


def draw_target_chip(frame, box, state):
    """
    Draws a small top-RIGHT PIP window showing a zoomed-in crop of `box`
    (the current tracked/candidate bbox). If box is None, shows a
    placeholder "NO TARGET" panel instead.

    Border colour follows the current pipeline state:
        green  = NanoTrack live (Tier 1)
        cyan   = YOLO scanning (Tier 2)
        orange = Re-ID check in progress (Tier 3)
        gray   = idle / no target
    """
    fh, fw = frame.shape[:2]
    x0 = fw - CHIP_SIZE - CHIP_MARGIN
    y0 = CHIP_MARGIN
    col = _ALGO_COLORS.get(state, (0, 255, 0))

    # Panel border + background
    cv2.rectangle(frame, (x0 - CHIP_BORDER, y0 - CHIP_BORDER),
                  (x0 + CHIP_SIZE + CHIP_BORDER, y0 + CHIP_SIZE + CHIP_BORDER),
                  col, CHIP_BORDER)
    cv2.rectangle(frame, (x0, y0), (x0 + CHIP_SIZE, y0 + CHIP_SIZE),
                  (20, 20, 20), -1)

    # Label above the chip, right-aligned-ish
    cv2.putText(frame, "TARGET", (x0, y0 - CHIP_BORDER - 6),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, col, 1, cv2.LINE_AA)

    if box is None:
        cv2.putText(frame, "NO TGT", (x0 + 14, y0 + CHIP_SIZE // 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (120, 120, 120), 1, cv2.LINE_AA)
        return

    x1, y1, x2, y2 = (int(v) for v in box)
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(fw, x2), min(fh, y2)
    if x2 - x1 < 2 or y2 - y1 < 2:
        cv2.putText(frame, "NO TGT", (x0 + 14, y0 + CHIP_SIZE // 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (120, 120, 120), 1, cv2.LINE_AA)
        return

    crop = frame[y1:y2, x1:x2].copy()

    # Fit crop into CHIP_SIZE square, preserving aspect ratio, letterboxed
    ch, cw = crop.shape[:2]
    scale = min(CHIP_SIZE / cw, CHIP_SIZE / ch)
    nw, nh = max(1, int(cw * scale)), max(1, int(ch * scale))
    resized = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_LINEAR)

    pad = np.zeros((CHIP_SIZE, CHIP_SIZE, 3), dtype=np.uint8)
    dx, dy = (CHIP_SIZE - nw) // 2, (CHIP_SIZE - nh) // 2
    pad[dy:dy + nh, dx:dx + nw] = resized

    frame[y0:y0 + CHIP_SIZE, x0:x0 + CHIP_SIZE] = pad

    # Crosshair overlay on chip to mark center
    cx, cy = x0 + CHIP_SIZE // 2, y0 + CHIP_SIZE // 2
    cv2.line(frame, (cx - 8, cy), (cx + 8, cy), col, 1)
    cv2.line(frame, (cx, cy - 8), (cx, cy + 8), col, 1)


# ─────────────────────────────────────────────────────────────────────────────
# MAIN LOOP  —  THREE-TIER STATE MACHINE
# ─────────────────────────────────────────────────────────────────────────────
def main():
    use_nano = verify_nano_assets()
    print(f"[MAIN] Tier1 backend = {'NanoTrack' if use_nano else 'CSRT'}")

    # Initialise all three tiers
    nano    = NanoWrapper(use_nano)
    yolo    = YOLODetector()          # NPU detector, via detection.py
    enc     = ReIDEncoder()
    bank    = TemplateBank(enc)

    if not yolo.available:
        print("[MAIN] WARNING: YOLO/NPU unavailable — "
              "no auto-detect or re-search will happen; user must tap to seed")

    cap          = open_camera()
    is_video     = False
    # Start in YOLO_SCAN instead of IDLE, since YOLO should run immediately
    # from a cold start looking for a drone (no target locked yet).
    state        = State.YOLO_SCAN if yolo.available else State.IDLE
    frame_n      = 0          # frame counter for template saving

    # Last-known bbox, used to drive the target chip PIP window even
    # while we're mid-YOLO-scan / mid-Re-ID-check (candidate box).
    last_chip_box = None

    fps_times    = collections.deque(maxlen=FPS_WINDOW)
    last_fps_log = time.time()

    encode_params = [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_QUALITY]

    print(f"[MAIN] Flask on http://{FLASK_HOST}:{FLASK_PORT}/")
    print("[MAIN] Capture loop started. Ctrl-C to stop.")

    try:
        while not _shutdown.is_set():
            t0 = time.time()

            # ── source switch ─────────────────────────────────────────
            new_src = pop_source()
            if new_src is not None:
                cap.release()
                nano.reset(); bank.reset()
                state = State.YOLO_SCAN if yolo.available else State.IDLE
                last_chip_box = None
                if new_src == "camera":
                    cap = open_camera(); is_video = False
                    set_status("live camera")
                else:
                    nc = open_video(new_src)
                    if nc:
                        cap = nc; is_video = True
                        set_status(os.path.basename(new_src))
                    else:
                        cap = open_camera(); is_video = False
                        set_status("live camera (video failed)")

            # ── grab frame ────────────────────────────────────────────
            ok, frame = cap.read()
            if not ok or frame is None:
                if is_video:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    nano.reset(); bank.reset()
                    state = State.YOLO_SCAN if yolo.available else State.IDLE
                    last_chip_box = None
                    print("[MAIN] Video loop")
                else:
                    time.sleep(0.01)
                continue

            fh, fw = frame.shape[:2]
            frame_n += 1

            # ── user selection (always overrides) ─────────────────────
            sel = pop_selection()
            if sel is not None:
                box = selection_to_box(sel, fw, fh)
                if box is not None:
                    nano.reset(); bank.reset()
                    if nano.init(frame, box):
                        state = State.NANOTRACK
                        last_chip_box = box
                        print(f"[ALGO] User selected → {State.NANOTRACK}")
                    else:
                        state = State.YOLO_SCAN if yolo.available else State.IDLE
                        last_chip_box = None

            # ─────────────────────────────────────────────────────────
            # STATE MACHINE
            # ─────────────────────────────────────────────────────────
            box_to_draw = None
            cand_box = None   # current-frame YOLO candidate (if any)

            if state == State.IDLE:
                # Only reached when YOLO/NPU is unavailable — nothing to
                # do but wait for a manual tap.
                set_algo(State.IDLE)
                last_chip_box = None

            # ── TIER 1: NanoTrack ─────────────────────────────────────
            elif state == State.NANOTRACK:
                set_algo(State.NANOTRACK)
                box = nano.update(frame)

                if box is not None:
                    box_to_draw = box
                    last_chip_box = box
                    # Periodically save template
                    if frame_n % TEMPLATE_SAVE_EVERY == 0:
                        bank.try_save(frame, box)
                else:
                    # Target lost → activate YOLO
                    print(f"[ALGO] NanoTrack lost → {State.YOLO_SCAN}")
                    state = State.YOLO_SCAN
                    nano.reset()
                    # Keep showing the last known crop in the chip while
                    # we search, so the operator sees what we're looking for.

            # ── TIER 2: YOLO scan (NPU) ────────────────────────────────
            # Runs both when NanoTrack just lost the target AND when no
            # target has ever been locked (cold-start auto-detect).
            elif state == State.YOLO_SCAN:
                set_algo(State.YOLO_SCAN)

                if not yolo.available:
                    # No YOLO — can't detect/recover; go idle
                    print("[ALGO] YOLO/NPU unavailable → IDLE")
                    state = State.IDLE
                    last_chip_box = None
                elif frame_n % IDLE_SCAN_EVERY != 0:
                    # Throttled frame — skip inference, keep scanning
                    pass
                else:
                    dets = yolo.detect(frame)
                    if dets:
                        # Best candidate → check with Re-ID
                        best = dets[0]
                        cand_box = (best[0], best[1], best[2], best[3])
                        state = State.REID_CHECK
                        set_algo(State.REID_CHECK)

                        match, sim = bank.verify(frame, cand_box)
                        if match:
                            print(f"[ALGO] Re-ID MATCH (sim={sim:.3f}) → "
                                  f"re-seed {State.NANOTRACK}")
                            nano.reset()
                            if nano.init(frame, cand_box):
                                state = State.NANOTRACK
                                last_chip_box = cand_box
                            else:
                                state = State.YOLO_SCAN
                        else:
                            print(f"[ALGO] Re-ID NO MATCH (sim={sim:.3f}) → "
                                  f"continue {State.YOLO_SCAN}")
                            # Draw rejected candidate in red
                            x1, y1, x2, y2 = cand_box
                            cv2.rectangle(frame, (x1, y1), (x2, y2),
                                          (0, 0, 200), 1)
                            state = State.YOLO_SCAN
                            # Show the rejected candidate briefly in the
                            # chip too, so operator sees what was rejected.
                            last_chip_box = cand_box

                    # else: YOLO found nothing — keep scanning next frame
                    # (last_chip_box remains whatever it was, e.g. last
                    # good NanoTrack box or last rejected candidate)

            # ── draw ──────────────────────────────────────────────────
            if box_to_draw is not None:
                draw_box(frame, box_to_draw, state)

            draw_target_chip(frame, last_chip_box, state)
            draw_hud(frame, state, bank.count, is_video)

            # ── encode & push ─────────────────────────────────────────
            ok_enc, jbuf = cv2.imencode(".jpg", frame, encode_params)
            if ok_enc:
                push_frame_jpeg(jbuf.tobytes())

            # ── FPS ───────────────────────────────────────────────────
            fps_times.append(time.time() - t0)
            now = time.time()
            if now - last_fps_log >= FPS_LOG_EVERY_SEC:
                avg_dt = sum(fps_times) / len(fps_times) if fps_times else 1
                fps = 1.0 / avg_dt if avg_dt > 0 else 0
                set_fps(fps)
                print(f"[FPS] {fps:.1f}  state={state}  "
                      f"templates={bank.count}")
                last_fps_log = now

    except KeyboardInterrupt:
        print("\n[MAIN] Ctrl-C → shutting down")
    finally:
        _shutdown.set()
        cap.release()
        yolo.close()
        print("[MAIN] Done.")


if __name__ == "__main__":
    flask_thread = threading.Thread(target=run_flask, daemon=True)
    flask_thread.start()
    print(f"[FLASK] Serving on http://{FLASK_HOST}:{FLASK_PORT}/")
    main()

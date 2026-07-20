"""
tracking/reid_extras.py  —  optional Re-ID + velocity + auto-bbox helpers
===========================================================================
Extracted from nano_reid_test.py (the imshow/tkinter GUI version) with all
display and mouse-callback code removed. Pure logic — safe to import and
use headless on the Radxa.

Toggle this whole module on/off from config.py:
    ENABLE_REID_EXTRAS = True   # ReID confirm + velocity + scale-drift
    ENABLE_REID_EXTRAS = False  # main.py skips all of this, NanoTrack only

Pieces:
  ReIDEncoder     — OSNet (if torchreid installed) or histogram fallback
  TemplateBank    — smart template save + adaptive similarity threshold
  VelocityTracker — px/frame velocity + fast-move prediction
  auto_bbox()     — click point -> nearest-object bbox (dark-object contour)
"""

import cv2
import numpy as np
from collections import deque

# ── tunables (mirrors nano_reid_test.py) ────────────────────────────────────
AUTO_BBOX_EXPAND   = 1.4
AUTO_BBOX_MIN_AREA = 10
AUTO_BBOX_MAX_AREA = 80000
AUTO_DARK_THRESH   = 100

TEMPLATE_SAVE_EVERY    = 15
TEMPLATE_BANK_SIZE     = 10
BBOX_STABLE_RATIO      = 0.25
MIN_BBOX_SIZE          = 16

SIMILARITY_THR_BASE    = 0.55
ADAPTIVE_THR_FACTOR    = 0.85
MIN_TEMPLATES_ADAPTIVE = 5

VEL_HISTORY        = 5
VEL_HIGH_THRESHOLD = 40

SCALE_DRIFT_RATIO  = 1.8
REID_CHECK_EVERY   = 20
RESEED_EVERY        = 60


# ── Re-ID encoder ─────────────────────────────────────────────────────────────
try:
    import torch
    import torch.nn.functional as F
    import torchreid
    HAVE_REID = True
except ImportError:
    HAVE_REID = False


class ReIDEncoder:
    def __init__(self):
        self.ready = False
        if HAVE_REID:
            try:
                self.device = torch.device(
                    "cuda" if torch.cuda.is_available() else "cpu")
                print(f"[ReID] Loading OSNet-0.25 on {self.device} ...")
                self.model = torchreid.models.build_model(
                    name="osnet_x0_25", num_classes=1, pretrained=True)
                self.model.eval().to(self.device)
                self.mean = torch.tensor([0.485, 0.456, 0.406],
                            device=self.device).view(1, 3, 1, 1)
                self.std  = torch.tensor([0.229, 0.224, 0.225],
                            device=self.device).view(1, 3, 1, 1)
                self.ready = True
                print("[ReID] OSNet-0.25 ready")
            except Exception as e:
                print(f"[ReID] OSNet load failed ({e}) — using histogram fallback")
        else:
            print("[ReID] torchreid not found — using histogram fallback")

    def encode(self, frame, box_xyxy):
        x1, y1, x2, y2 = (int(v) for v in box_xyxy)
        fh, fw = frame.shape[:2]
        x1 = max(0, x1); y1 = max(0, y1)
        x2 = min(fw, x2); y2 = min(fh, y2)
        if x2 - x1 < MIN_BBOX_SIZE or y2 - y1 < MIN_BBOX_SIZE:
            return None
        crop = frame[y1:y2, x1:x2]
        try:
            return self._osnet(crop) if self.ready else self._histogram(crop)
        except Exception as e:
            print(f"[ReID] encode error: {e}")
            return None

    def _osnet(self, crop):
        img = cv2.resize(crop, (128, 256))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        t   = torch.from_numpy(img).permute(2, 0, 1).unsqueeze(0).to(self.device)
        t   = (t - self.mean) / self.std
        with torch.no_grad():
            feat = self.model(t)
            feat = F.normalize(feat, p=2, dim=1)
        return feat.squeeze(0).cpu().numpy().astype(np.float32)

    def _histogram(self, crop):
        img  = cv2.resize(crop, (64, 64))
        hist = [cv2.calcHist([img], [ch], None, [64], [0, 256]).flatten()
                for ch in range(3)]
        vec  = np.concatenate(hist).astype(np.float32)
        norm = np.linalg.norm(vec)
        return vec / norm if norm > 0 else vec

    @staticmethod
    def similarity(a, b):
        if a is None or b is None:
            return 0.0
        a = a / (np.linalg.norm(a) + 1e-8)
        b = b / (np.linalg.norm(b) + 1e-8)
        return float(np.dot(a, b))


# ── template bank ─────────────────────────────────────────────────────────────
class TemplateBank:
    def __init__(self, encoder):
        self._enc        = encoder
        self._vecs        = deque(maxlen=TEMPLATE_BANK_SIZE)
        self.threshold     = SIMILARITY_THR_BASE
        self.last_score    = None
        self.last_status   = "NO TEMPLATES"

    def try_save(self, frame, box, prev_box):
        x1, y1, x2, y2 = box
        w, h = x2 - x1, y2 - y1
        fh, fw = frame.shape[:2]
        if x1 < 2 or y1 < 2 or x2 > fw - 2 or y2 > fh - 2:
            return False
        if w < MIN_BBOX_SIZE or h < MIN_BBOX_SIZE:
            return False
        if prev_box is not None:
            px1, py1, px2, py2 = prev_box
            prev_area = max(1, (px2 - px1) * (py2 - py1))
            ratio = abs(w * h - prev_area) / prev_area
            if ratio > BBOX_STABLE_RATIO:
                return False
        vec = self._enc.encode(frame, box)
        if vec is None:
            return False
        self._vecs.append(vec)
        self._update_adaptive_threshold()
        return True

    def _update_adaptive_threshold(self):
        if len(self._vecs) < MIN_TEMPLATES_ADAPTIVE:
            self.threshold = SIMILARITY_THR_BASE
            return
        vecs = list(self._vecs)
        sims = [ReIDEncoder.similarity(vecs[i], vecs[j])
                for i in range(len(vecs))
                for j in range(i + 1, len(vecs))]
        if sims:
            self.threshold = max(0.35, float(np.mean(sims)) * ADAPTIVE_THR_FACTOR)

    def verify(self, frame, box):
        if len(self._vecs) == 0:
            self.last_status = "NO TEMPLATES"
            return True, 1.0
        vec = self._enc.encode(frame, box)
        if vec is None:
            self.last_status = "BAD CROP"
            return True, 1.0
        scores  = [ReIDEncoder.similarity(vec, v) for v in self._vecs]
        best    = float(max(scores))
        is_same = best >= self.threshold
        self.last_score  = best
        self.last_status = f"{'SAME' if is_same else 'DIFF'}  {best:.3f}"
        return is_same, best

    def reset(self):
        self._vecs.clear()
        self.threshold   = SIMILARITY_THR_BASE
        self.last_score  = None
        self.last_status = "NO TEMPLATES"

    @property
    def count(self):
        return len(self._vecs)


# ── velocity tracker ──────────────────────────────────────────────────────────
class VelocityTracker:
    def __init__(self):
        self._centers = deque(maxlen=VEL_HISTORY)

    def update(self, box):
        self._centers.append(((box[0] + box[2]) // 2, (box[1] + box[3]) // 2))

    def velocity(self):
        if len(self._centers) < 2:
            return 0.0, 0.0, 0.0
        dx = self._centers[-1][0] - self._centers[0][0]
        dy = self._centers[-1][1] - self._centers[0][1]
        n  = len(self._centers) - 1
        vx, vy = dx / n, dy / n
        return vx, vy, (vx ** 2 + vy ** 2) ** 0.5

    def predicted_center(self):
        if len(self._centers) < 2:
            return None
        vx, vy, _ = self.velocity()
        cx, cy = self._centers[-1]
        return int(cx + vx), int(cy + vy)

    def reset(self):
        self._centers.clear()


# ── auto bbox from a click point ────────────────────────────────────────────
def auto_bbox(frame, click_x, click_y):
    """
    Given a click point, find the nearest dark object and return its bbox.
    Returns (x1,y1,x2,y2) — always returns something (falls back to a
    fixed-size box at the click point if no contour is found nearby).
    """
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    fh, fw = frame.shape[:2]

    _, mask = cv2.threshold(gray, AUTO_DARK_THRESH, 255, cv2.THRESH_BINARY_INV)
    adapt = cv2.adaptiveThreshold(gray, 255,
                                  cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                  cv2.THRESH_BINARY_INV, 31, 8)
    mask = cv2.bitwise_or(mask, adapt)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    mask   = cv2.morphologyEx(mask, cv2.MORPH_OPEN,  kernel)
    mask   = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)

    best_box  = None
    best_dist = float("inf")

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < AUTO_BBOX_MIN_AREA or area > AUTO_BBOX_MAX_AREA:
            continue
        x, y, w, h = cv2.boundingRect(cnt)
        cx = x + w // 2
        cy = y + h // 2
        dist = ((cx - click_x) ** 2 + (cy - click_y) ** 2) ** 0.5
        if dist < best_dist:
            best_dist = dist
            best_box  = (x, y, w, h)

    if best_box is None:
        size = 60
        x1 = max(0, click_x - size // 2)
        y1 = max(0, click_y - size // 2)
        x2 = min(fw, click_x + size // 2)
        y2 = min(fh, click_y + size // 2)
        return (x1, y1, x2, y2)

    x, y, w, h = best_box
    cx, cy = x + w // 2, y + h // 2
    nw = int(w * AUTO_BBOX_EXPAND)
    nh = int(h * AUTO_BBOX_EXPAND)
    x1 = max(0,  cx - nw // 2)
    y1 = max(0,  cy - nh // 2)
    x2 = min(fw, cx + nw // 2)
    y2 = min(fh, cy + nh // 2)
    return (x1, y1, x2, y2)

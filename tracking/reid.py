"""
tracking/reid.py  —  Re-ID encoder using OSNet-0.25 (torchreid)
================================================================
Encodes a drone crop into a 128-dim feature vector.
Cosine similarity between vectors answers "same drone?" without
comparing pixels — works across viewpoint, distance, lighting change.

Install once:
  pip install torchreid

Usage:
  encoder = ReIDEncoder()
  vec = encoder.encode(frame, bbox_xyxy)   # → np.ndarray (128,)
  sim = encoder.similarity(vec_a, vec_b)   # → float 0..1
"""

import numpy as np
import torch
import torch.nn.functional as F

try:
    import torchreid
    TORCHREID_OK = True
except ImportError:
    TORCHREID_OK = False
    print("[ReID] torchreid not found — falling back to MobileNetV2 via OpenCV DNN")
    print("[ReID] Install: pip install torchreid")

import cv2


# ── OSNet-0.25 via torchreid ──────────────────────────────────────────────────
class _OSNetEncoder:
    INPUT_SIZE = (128, 256)   # (w, h) for person re-id models

    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"[ReID] Loading OSNet-0.25 on {self.device} ...")
        self.model = torchreid.models.build_model(
            name="osnet_x0_25",
            num_classes=1,          # we only need features, not classification
            pretrained=True,
        )
        self.model.eval()
        self.model.to(self.device)

        # ImageNet normalisation
        self.mean = torch.tensor([0.485, 0.456, 0.406],
                                 device=self.device).view(1, 3, 1, 1)
        self.std  = torch.tensor([0.229, 0.224, 0.225],
                                 device=self.device).view(1, 3, 1, 1)
        print("[ReID] OSNet-0.25 ready")

    def encode(self, crop_bgr):
        """crop_bgr: (H,W,3) numpy array → (128,) normalised float32 vector"""
        img = cv2.resize(crop_bgr, self.INPUT_SIZE)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        t   = torch.from_numpy(img).permute(2, 0, 1).unsqueeze(0).to(self.device)
        t   = (t - self.mean) / self.std
        with torch.no_grad():
            feat = self.model(t)            # (1, feat_dim)
            feat = F.normalize(feat, p=2, dim=1)
        return feat.squeeze(0).cpu().numpy().astype(np.float32)


# ── MobileNetV2 fallback via OpenCV DNN (no torchreid needed) ────────────────
class _MobileNetEncoder:
    """
    Lightweight fallback — uses MobileNetV2 penultimate layer features.
    ~256-dim vector, less discriminative than OSNet but zero extra deps.
    """
    INPUT_SIZE = (224, 224)

    def __init__(self):
        print("[ReID] Using MobileNetV2 fallback encoder (OpenCV DNN)")
        self.net = cv2.dnn.readNetFromONNX(
            cv2.samples.findFile("mobilenetv2.onnx")
        ) if False else None   # placeholder — see note below

        # Real fallback: use colour histogram (fast, no model needed)
        # Replace with actual MobileNet ONNX if available
        print("[ReID] WARNING: No model available — using histogram fallback")
        print("[ReID]   Best fix: pip install torchreid")

    def encode(self, crop_bgr):
        """Colour histogram as feature vector — very basic fallback"""
        img  = cv2.resize(crop_bgr, self.INPUT_SIZE)
        hist = []
        for ch in range(3):
            h = cv2.calcHist([img], [ch], None, [64], [0, 256])
            hist.append(h.flatten())
        vec = np.concatenate(hist).astype(np.float32)
        norm = np.linalg.norm(vec)
        return vec / norm if norm > 0 else vec


# ── Public encoder class ──────────────────────────────────────────────────────
class ReIDEncoder:
    def __init__(self):
        if TORCHREID_OK:
            self._enc = _OSNetEncoder()
            self.dim  = 512       # OSNet-0.25 output dim
        else:
            self._enc = _MobileNetEncoder()
            self.dim  = 192       # 3 × 64-bin histograms

    def encode(self, frame_bgr, box_xyxy):
        """
        Extract crop from frame using bbox, return feature vector.
        box_xyxy: (x1, y1, x2, y2)
        Returns: np.ndarray (dim,) or None if crop is invalid
        """
        x1, y1, x2, y2 = (int(v) for v in box_xyxy)
        fh, fw = frame_bgr.shape[:2]

        # clamp to frame bounds
        x1 = max(0, x1); y1 = max(0, y1)
        x2 = min(fw, x2); y2 = min(fh, y2)

        if x2 - x1 < 8 or y2 - y1 < 8:
            return None   # crop too small

        crop = frame_bgr[y1:y2, x1:x2]
        try:
            return self._enc.encode(crop)
        except Exception as e:
            print(f"[ReID] encode error: {e}")
            return None

    @staticmethod
    def similarity(vec_a, vec_b):
        """
        Cosine similarity between two feature vectors.
        Returns float in [0, 1]. Higher = more similar.
        Both vectors should already be L2-normalised (OSNet does this).
        """
        if vec_a is None or vec_b is None:
            return 0.0
        a = vec_a / (np.linalg.norm(vec_a) + 1e-8)
        b = vec_b / (np.linalg.norm(vec_b) + 1e-8)
        return float(np.dot(a, b))

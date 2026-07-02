"""Re-ID encoder using OSNet if available, with a lightweight fallback."""

import numpy as np
import torch
import torch.nn.functional as F

try:
    import torchreid

    TORCHREID_OK = True
except ImportError:
    TORCHREID_OK = False
    print("[ReID] torchreid not found — falling back to histogram features")

import cv2


class _OSNetEncoder:
    INPUT_SIZE = (128, 256)

    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"[ReID] Loading OSNet-0.25 on {self.device} ...")
        self.model = torchreid.models.build_model(name="osnet_x0_25", num_classes=1, pretrained=True)
        self.model.eval()
        self.model.to(self.device)
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=self.device).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=self.device).view(1, 3, 1, 1)
        print("[ReID] OSNet-0.25 ready")

    def encode(self, crop_bgr):
        img = cv2.resize(crop_bgr, self.INPUT_SIZE)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        t = torch.from_numpy(img).permute(2, 0, 1).unsqueeze(0).to(self.device)
        t = (t - self.mean) / self.std
        with torch.no_grad():
            feat = self.model(t)
            feat = F.normalize(feat, p=2, dim=1)
        return feat.squeeze(0).cpu().numpy().astype(np.float32)


class _HistogramEncoder:
    INPUT_SIZE = (224, 224)

    def __init__(self):
        print("[ReID] Using histogram fallback encoder")

    def encode(self, crop_bgr):
        img = cv2.resize(crop_bgr, self.INPUT_SIZE)
        hist = []
        for ch in range(3):
            h = cv2.calcHist([img], [ch], None, [64], [0, 256])
            hist.append(h.flatten())
        vec = np.concatenate(hist).astype(np.float32)
        norm = np.linalg.norm(vec)
        return vec / norm if norm > 0 else vec


class ReIDEncoder:
    def __init__(self):
        if TORCHREID_OK:
            self._enc = _OSNetEncoder()
            self.dim = 512
        else:
            self._enc = _HistogramEncoder()
            self.dim = 192

    def encode(self, frame_bgr, box_xyxy):
        x1, y1, x2, y2 = (int(v) for v in box_xyxy)
        fh, fw = frame_bgr.shape[:2]
        x1 = max(0, x1)
        y1 = max(0, y1)
        x2 = min(fw, x2)
        y2 = min(fh, y2)
        if x2 - x1 < 8 or y2 - y1 < 8:
            return None
        crop = frame_bgr[y1:y2, x1:x2]
        try:
            return self._enc.encode(crop)
        except Exception as exc:
            print(f"[ReID] encode error: {exc}")
            return None

    @staticmethod
    def similarity(vec_a, vec_b):
        if vec_a is None or vec_b is None:
            return 0.0
        a = vec_a / (np.linalg.norm(vec_a) + 1e-8)
        b = vec_b / (np.linalg.norm(vec_b) + 1e-8)
        return float(np.dot(a, b))

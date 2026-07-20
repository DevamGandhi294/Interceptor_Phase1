"""
tracking/bw_mask.py  —  B&W blob detector + verifier
=====================================================
Dual role:
  1. DETECTION  — find isolated dark blob in full frame (works at 70m+)
  2. VERIFICATION — confirm dark blob still at tracked bbox

Method: adaptive threshold + connected components + isolation scoring
  Sky = bright → black in mask
  Drone = dark → white blob in mask
  Isolated small square blob = drone candidate

Public API:
  verifier = BWMaskVerifier()
  
  # Detection (no bbox needed)
  box, score = verifier.suggest_drone(frame)
  
  # Verification (with tracked bbox)
  is_drone, score = verifier.verify(frame, box_xyxy)
  
  # Display
  verifier.show_window(frame, box_xyxy, "B&W Mask")
"""

import cv2
import numpy as np
from config import (
    BW_DARK_THRESHOLD,
    BW_BLOB_MIN_AREA,
    BW_BLOB_MAX_AREA,
    BW_ISOLATION_MIN_DIST,
    BW_ASPECT_MAX,
    BW_MATCH_IOU,
)


def _iou(a, b):
    ix1=max(a[0],b[0]); iy1=max(a[1],b[1])
    ix2=min(a[2],b[2]); iy2=min(a[3],b[3])
    inter=max(0,ix2-ix1)*max(0,iy2-iy1)
    ua=(a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-inter
    return inter/ua if ua>0 else 0.0


class BWMaskVerifier:
    def __init__(self):
        self._last_ok    = False
        self._last_score = 0.0
        self._all_blobs  = []
        self._drone_blob = None

    # ── build mask ────────────────────────────────────────────────────────────
    def _build_mask(self, frame):
        """Adaptive + global threshold combined. Returns binary mask."""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # adaptive — finds pixels darker than local sky
        adapt = cv2.adaptiveThreshold(
            gray, 255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV,
            blockSize=31, C=6)

        # global fixed — catches very dark objects
        _, fixed = cv2.threshold(
            gray, BW_DARK_THRESHOLD, 255, cv2.THRESH_BINARY_INV)

        mask   = cv2.bitwise_or(adapt, fixed)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3,3))
        mask   = cv2.morphologyEx(mask, cv2.MORPH_OPEN,  kernel)
        mask   = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        return mask, gray

    # ── find blobs ────────────────────────────────────────────────────────────
    def _find_blobs(self, mask):
        """Connected components → filtered blob list with isolation scores."""
        num_labels, labels, stats, centroids = \
            cv2.connectedComponentsWithStats(mask, connectivity=8)

        blobs = []
        for i in range(1, num_labels):
            area = stats[i, cv2.CC_STAT_AREA]
            if area < BW_BLOB_MIN_AREA or area > BW_BLOB_MAX_AREA:
                continue
            x  = stats[i, cv2.CC_STAT_LEFT]
            y  = stats[i, cv2.CC_STAT_TOP]
            bw = stats[i, cv2.CC_STAT_WIDTH]
            bh = stats[i, cv2.CC_STAT_HEIGHT]
            cx, cy = float(centroids[i][0]), float(centroids[i][1])
            aspect = max(bw,bh) / (min(bw,bh) + 1e-5)
            if aspect > BW_ASPECT_MAX:
                continue
            blobs.append({
                "box":    (int(x), int(y), int(x+bw), int(y+bh)),
                "center": (cx, cy),
                "area":   int(area),
                "aspect": float(aspect),
            })

        # compute isolation = distance to nearest other blob
        for i, b in enumerate(blobs):
            cx, cy = b["center"]
            min_d  = float("inf")
            for j, o in enumerate(blobs):
                if i == j: continue
                ox, oy = o["center"]
                d = ((cx-ox)**2+(cy-oy)**2)**0.5
                if d < min_d: min_d = d
            b["isolation"] = min_d if min_d != float("inf") else 9999.0

        return blobs

    # ── score blob ────────────────────────────────────────────────────────────
    def _score_blob(self, blob):
        iso_score    = min(1.0, blob["isolation"] / BW_ISOLATION_MIN_DIST)
        area_norm    = blob["area"] / BW_BLOB_MAX_AREA
        size_score   = max(0.0, 1.0 - abs(area_norm - 0.15))
        aspect_score = max(0.0, 1.0-(blob["aspect"]-1.0)/(BW_ASPECT_MAX-1.0))
        return iso_score*0.5 + size_score*0.3 + aspect_score*0.2

    # ── DETECTION: find drone in full frame ───────────────────────────────────
    def suggest_drone(self, frame):
        """
        Scan full frame for most isolated small dark blob.
        Use when no bbox exists yet — works at 70m+ where YOLO fails.
        Returns (box_xyxy, score) or (None, 0.0)
        """
        mask, _      = self._build_mask(frame)
        blobs        = self._find_blobs(mask)
        self._all_blobs = blobs

        if not blobs:
            return None, 0.0

        best = max(blobs, key=self._score_blob)
        score = self._score_blob(best)

        # must be sufficiently isolated to be a drone candidate
        if best["isolation"] < BW_ISOLATION_MIN_DIST * 0.5:
            return None, 0.0

        self._drone_blob = best
        return best["box"], score

    # ── VERIFICATION: is bbox still on drone? ─────────────────────────────────
    def verify(self, frame, box_xyxy):
        """
        Check if tracked bbox contains a valid drone blob.
        Returns (is_drone: bool, score: float)
        """
        mask, _      = self._build_mask(frame)
        blobs        = self._find_blobs(mask)
        self._all_blobs = blobs

        x1,y1,x2,y2 = (int(v) for v in box_xyxy)
        tracked = (x1,y1,x2,y2)

        best_blob  = None
        best_score = 0.0

        for blob in blobs:
            iou_s  = _iou(blob["box"], tracked)
            bcx,bcy = blob["center"]
            inside = (x1<=bcx<=x2 and y1<=bcy<=y2)
            if iou_s < BW_MATCH_IOU and not inside:
                continue
            score = self._score_blob(blob)
            if score > best_score:
                best_score = score
                best_blob  = blob

        self._drone_blob = best_blob
        self._last_score = best_score
        is_drone = (best_blob is not None and
                    best_blob["isolation"] >= BW_ISOLATION_MIN_DIST * 0.5)
        self._last_ok = is_drone
        return is_drone, best_score

    # ── DISPLAY: annotated mask for side window ───────────────────────────────
    def build_display(self, frame, box_xyxy=None):
        """
        Build annotated B&W mask BGR image for side window display.
          Gray box    = normal blob
          Yellow box  = isolated blob (drone candidate)
          Cyan box    = matched drone blob
          Green bbox  = drone confirmed at tracked position
          Red bbox    = drone not found at tracked position
        """
        mask, gray = self._build_mask(frame)
        display    = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
        fh, fw     = display.shape[:2]

        # draw all blobs
        for blob in self._all_blobs:
            bx1,by1,bx2,by2 = blob["box"]
            iso = blob["isolation"]
            col = (0,220,255) if iso >= BW_ISOLATION_MIN_DIST else (80,80,80)
            cv2.rectangle(display,(bx1,by1),(bx2,by2),col,1)
            cv2.putText(display,
                        f"i={iso:.0f}",
                        (bx1, max(by1-3,10)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.3, col, 1)

        # highlight matched drone blob
        if self._drone_blob is not None:
            bx1,by1,bx2,by2 = self._drone_blob["box"]
            cv2.rectangle(display,(bx1-2,by1-2),(bx2+2,by2+2),(255,255,0),2)
            cv2.putText(display,"DRONE",
                        (bx1,max(by1-8,12)),
                        cv2.FONT_HERSHEY_SIMPLEX,0.4,(255,255,0),1)

        # draw tracked bbox
        if box_xyxy is not None:
            x1,y1,x2,y2 = (int(v) for v in box_xyxy)
            col = (0,255,0) if self._last_ok else (0,60,255)
            cv2.rectangle(display,(x1,y1),(x2,y2),col,2)

        # status bar
        sc = (0,255,0) if self._last_ok else (0,60,255)
        cv2.putText(display,
                    f"{'DRONE' if self._last_ok else 'NO DRONE'}"
                    f"  score={self._last_score:.2f}"
                    f"  blobs={len(self._all_blobs)}",
                    (4, fh-8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, sc, 1)
        return display

    def show_window(self, frame, box_xyxy=None, window_name="B&W Mask"):
        disp = self.build_display(frame, box_xyxy)
        cv2.imshow(window_name, disp)

    @property
    def last_score(self): return self._last_score
    @property
    def last_ok(self):    return self._last_ok

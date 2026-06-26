"""
tracking/bw_mask.py  —  Isolated blob detector for drone verification
======================================================================
Method 3: Connected components → find isolated dark blobs against sky.

Logic:
  1. Convert frame to grayscale + adaptive threshold
  2. Find all dark blobs (connected components)
  3. Score each blob by isolation — distance to nearest other blob
  4. Check if NanoTrack bbox contains a blob that is:
       - right size  (not too big = cloud, not too small = noise)
       - isolated    (far from other blobs = likely drone, not cloud edge)
       - roughly square (drone aspect ratio, not bird/streak)
  5. Return: is_drone, score, annotated mask

Tuning in config.py:
  BW_DARK_THRESHOLD     — pixel brightness cutoff (sky=bright, drone=dark)
  BW_BLOB_MIN_AREA      — minimum blob area in pixels
  BW_BLOB_MAX_AREA      — maximum blob area in pixels
  BW_ISOLATION_MIN_DIST — min distance to nearest blob to be "isolated"
  BW_ASPECT_MAX         — max aspect ratio (w/h or h/w) — filters birds/streaks
  BW_MATCH_IOU          — min IoU between blob bbox and tracked bbox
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
    """IoU between two boxes (x1,y1,x2,y2)."""
    ix1 = max(a[0], b[0]); iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2]); iy2 = min(a[3], b[3])
    inter = max(0, ix2-ix1) * max(0, iy2-iy1)
    ua = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - inter
    return inter/ua if ua > 0 else 0.0


def _box_center(box):
    return ((box[0]+box[2])/2.0, (box[1]+box[3])/2.0)


class BWMaskVerifier:
    """
    Verifies drone presence using isolated blob detection.
    Drone against sky = small isolated dark blob, roughly square.
    Cloud = large blob. Bird = elongated blob. Sky = no blob.
    """

    def __init__(self):
        self._last_mask   = None
        self._last_score  = 0.0
        self._last_ok     = False
        self._all_blobs   = []   # all blobs found this frame (for display)
        self._drone_blob  = None # blob matching tracked bbox

    # ── main verify ───────────────────────────────────────────────────────────
    def verify(self, frame, box_xyxy):
        """
        Check if tracked bbox contains an isolated dark blob.

        Returns:
          is_drone : bool   — True if blob found and passes all filters
          score    : float  — isolation + size score (0..1), higher = more drone-like
          mask     : ndarray — grayscale mask of dark blobs (for display)
        """
        fh, fw = frame.shape[:2]

        # ── step 1: build dark blob mask ──────────────────────────────────────
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # adaptive threshold — adjusts to local sky brightness
        # THRESH_BINARY_INV: dark pixels → white in mask
        mask = cv2.adaptiveThreshold(
            gray, 255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV,
            blockSize=31,    # neighbourhood size (must be odd)
            C=8              # constant subtracted from mean
        )

        # also apply global threshold as fallback
        _, global_mask = cv2.threshold(
            gray, BW_DARK_THRESHOLD, 255, cv2.THRESH_BINARY_INV)

        # combine both — blob must show in at least one
        mask = cv2.bitwise_or(mask, global_mask)

        # clean noise
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        mask   = cv2.morphologyEx(mask, cv2.MORPH_OPEN,  kernel, iterations=1)
        mask   = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=1)

        # ── step 2: connected components ──────────────────────────────────────
        num_labels, labels, stats, centroids = \
            cv2.connectedComponentsWithStats(mask, connectivity=8)

        # collect valid blobs (skip label 0 = background)
        blobs = []
        for i in range(1, num_labels):
            area = stats[i, cv2.CC_STAT_AREA]
            if area < BW_BLOB_MIN_AREA or area > BW_BLOB_MAX_AREA:
                continue

            x  = stats[i, cv2.CC_STAT_LEFT]
            y  = stats[i, cv2.CC_STAT_TOP]
            bw = stats[i, cv2.CC_STAT_WIDTH]
            bh = stats[i, cv2.CC_STAT_HEIGHT]
            cx, cy = centroids[i]

            # aspect ratio filter — reject elongated birds/streaks
            aspect = max(bw, bh) / (min(bw, bh) + 1e-5)
            if aspect > BW_ASPECT_MAX:
                continue

            blobs.append({
                "box":     (int(x), int(y), int(x+bw), int(y+bh)),
                "center":  (float(cx), float(cy)),
                "area":    int(area),
                "aspect":  float(aspect),
                "label":   i,
            })

        self._all_blobs = blobs

        # ── step 3: isolation score for each blob ─────────────────────────────
        # isolation = distance to nearest other blob center
        for i, blob in enumerate(blobs):
            cx, cy = blob["center"]
            min_dist = float("inf")
            for j, other in enumerate(blobs):
                if i == j:
                    continue
                ox, oy = other["center"]
                d = ((cx-ox)**2 + (cy-oy)**2)**0.5
                if d < min_dist:
                    min_dist = d
            blob["isolation"] = min_dist if min_dist != float("inf") else 9999.0

        # ── step 4: match blobs against tracked bbox ──────────────────────────
        x1, y1, x2, y2 = (int(v) for v in box_xyxy)
        tracked_box = (x1, y1, x2, y2)

        best_blob  = None
        best_score = 0.0

        for blob in blobs:
            # IoU between blob bbox and tracked bbox
            iou_score = _iou(blob["box"], tracked_box)

            # also check if blob center is inside tracked bbox
            bcx, bcy = blob["center"]
            inside = (x1 <= bcx <= x2 and y1 <= bcy <= y2)

            if iou_score < BW_MATCH_IOU and not inside:
                continue   # blob not in tracked region

            # isolation score — normalised (higher dist = more isolated = better)
            iso_score = min(1.0, blob["isolation"] / BW_ISOLATION_MIN_DIST)

            # size score — penalise too small or too large
            area_norm = blob["area"] / BW_BLOB_MAX_AREA
            size_score = 1.0 - abs(area_norm - 0.15)   # sweet spot ~15% of max
            size_score = max(0.0, size_score)

            # aspect score — closer to square = better
            aspect_score = 1.0 - (blob["aspect"] - 1.0) / (BW_ASPECT_MAX - 1.0)
            aspect_score = max(0.0, aspect_score)

            # combined score
            score = (iso_score * 0.5 +
                     size_score * 0.3 +
                     aspect_score * 0.2)

            if score > best_score:
                best_score = score
                best_blob  = blob

        self._drone_blob = best_blob
        self._last_score = best_score

        # is_drone = blob found + isolation passes minimum threshold
        is_drone = (best_blob is not None and
                    best_blob["isolation"] >= BW_ISOLATION_MIN_DIST * 0.5)

        self._last_ok = is_drone

        return is_drone, best_score, mask

    # ── full frame mask for display ───────────────────────────────────────────
    def full_frame_mask(self, frame, box_xyxy=None):
        """
        Returns annotated B&W mask frame (BGR) for display window.
        Shows:
          - all dark blobs as white regions
          - each blob's isolation score as label
          - tracked bbox in green (drone found) or red (not found)
          - drone candidate blob highlighted in cyan
        """
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        mask = cv2.adaptiveThreshold(
            gray, 255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV,
            blockSize=31, C=8)
        _, gm = cv2.threshold(gray, BW_DARK_THRESHOLD, 255, cv2.THRESH_BINARY_INV)
        mask  = cv2.bitwise_or(mask, gm)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        mask   = cv2.morphologyEx(mask, cv2.MORPH_OPEN,  kernel)
        mask   = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

        display = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
        fh, fw  = display.shape[:2]

        # draw all valid blobs with isolation score
        for blob in self._all_blobs:
            bx1, by1, bx2, by2 = blob["box"]
            iso  = blob["isolation"]
            col  = (120, 120, 120)   # gray = normal blob

            # highlight isolated blobs (potential drone candidates)
            if iso >= BW_ISOLATION_MIN_DIST:
                col = (0, 220, 255)  # yellow = isolated = drone candidate

            cv2.rectangle(display, (bx1, by1), (bx2, by2), col, 1)
            cv2.putText(display,
                        f"iso={iso:.0f} a={blob['area']}",
                        (bx1, max(by1-4, 10)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.32, col, 1)

        # highlight matched drone blob
        if self._drone_blob is not None:
            bx1, by1, bx2, by2 = self._drone_blob["box"]
            cv2.rectangle(display, (bx1-2, by1-2), (bx2+2, by2+2),
                          (255, 255, 0), 2)   # cyan = matched drone blob
            cv2.putText(display, "DRONE BLOB",
                        (bx1, max(by1-10, 12)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 0), 1)

        # draw tracked bbox
        if box_xyxy is not None:
            x1, y1, x2, y2 = (int(v) for v in box_xyxy)
            col = (0, 255, 0) if self._last_ok else (0, 60, 255)
            cv2.rectangle(display, (x1, y1), (x2, y2), col, 2)

        # status overlay
        score_col = (0, 255, 0) if self._last_ok else (0, 60, 255)
        blobs_str = f"blobs={len(self._all_blobs)}"
        cv2.putText(display,
                    f"{'DRONE' if self._last_ok else 'NO DRONE'}"
                    f"  score={self._last_score:.2f}  {blobs_str}",
                    (6, fh-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.44, score_col, 1)

        self._last_mask = display
        return display

    # ── show window ───────────────────────────────────────────────────────────
    def show_window(self, frame, box_xyxy=None, window_name="B&W Mask"):
        mask_display = self.full_frame_mask(frame, box_xyxy)
        cv2.imshow(window_name, mask_display)

    # ── suggestion: most isolated blob in full frame ──────────────────────────
    def suggest_drone(self):
        """
        Returns the most isolated blob found in the last frame — regardless
        of where NanoTrack is pointing. Useful when tracking is lost.
        This is your idea: 'white dot far from every other element = drone'

        Returns (box_xyxy, isolation_score) or (None, 0)
        """
        if not self._all_blobs:
            return None, 0.0
        # sort by isolation score descending
        candidates = sorted(self._all_blobs,
                            key=lambda b: b["isolation"], reverse=True)
        best = candidates[0]
        if best["isolation"] >= BW_ISOLATION_MIN_DIST:
            return best["box"], best["isolation"]
        return None, 0.0

    @property
    def last_score(self):
        return self._last_score

    @property
    def last_ok(self):
        return self._last_ok
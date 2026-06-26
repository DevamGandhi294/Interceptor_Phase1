"""
dual_display.py  —  side-by-side raw + B&W mask display
========================================================
Drop-in replacement for the HUD section in main.py.

Shows:
  LEFT  = raw video with tracking box, HUD, YOLO detections
  RIGHT = B&W mask with same bbox, dark ratio score, verify status

Call show_dual() every frame instead of cv2.imshow()
"""

import cv2
import numpy as np


class DualDisplay:
    """
    Shows raw frame + B&W mask side by side in ONE window.
    Or optionally in two separate windows.
    """

    def __init__(self, width, height, mode="sidebyside"):
        """
        mode:
          "sidebyside"  — one wide window, raw left, mask right
          "separate"    — two windows
        """
        self.W    = width
        self.H    = height
        self.mode = mode

        self.WIN_MAIN = "Drone Tracker"
        self.WIN_MASK = "B&W Mask"

        if mode == "sidebyside":
            cv2.namedWindow(self.WIN_MAIN, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(self.WIN_MAIN, width * 2, height)
        else:
            cv2.namedWindow(self.WIN_MAIN, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(self.WIN_MAIN, width, height)
            cv2.namedWindow(self.WIN_MASK, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(self.WIN_MASK, width, height)

    def show(self, raw_display, mask_display):
        """
        raw_display  = frame with HUD already drawn (BGR)
        mask_display = B&W mask frame (BGR, from bw.full_frame_mask())
        Returns key pressed.
        """
        if self.mode == "sidebyside":
            # resize both to same height just in case
            if raw_display.shape[:2] != (self.H, self.W):
                raw_display  = cv2.resize(raw_display,  (self.W, self.H))
            if mask_display.shape[:2] != (self.H, self.W):
                mask_display = cv2.resize(mask_display, (self.W, self.H))

            # add divider line
            divider = np.zeros((self.H, 2, 3), dtype=np.uint8)
            divider[:] = (60, 60, 60)

            combined = np.hstack([raw_display, divider, mask_display])

            # labels at top
            cv2.putText(combined, "RAW + TRACKING",
                        (10, 20), cv2.FONT_HERSHEY_SIMPLEX,
                        0.55, (200, 200, 200), 1)
            cv2.putText(combined, "B&W MASK  (white=dark object)",
                        (self.W + 14, 20), cv2.FONT_HERSHEY_SIMPLEX,
                        0.55, (200, 200, 200), 1)

            cv2.imshow(self.WIN_MAIN, combined)

        else:
            cv2.imshow(self.WIN_MAIN, raw_display)
            cv2.imshow(self.WIN_MASK, mask_display)

        return cv2.waitKey(1) & 0xFF

    def destroy(self):
        cv2.destroyAllWindows()


def build_mask_display(bw_verifier, frame, box_xyxy,
                       algo_tag, yolo_verified, yolo_score):
    """
    Build the B&W mask display frame with overlays.

    bw_verifier   = BWMaskVerifier instance
    frame         = current raw frame
    box_xyxy      = current tracked bbox or None
    algo_tag      = current algo state string
    yolo_verified = True/False/None (None = not checked this frame)
    yolo_score    = YOLO confidence if verified, else None
    """
    # full frame mask
    mask_bgr = bw_verifier.full_frame_mask(frame, box_xyxy)

    fh, fw = mask_bgr.shape[:2]

    # ── YOLO verify overlay ───────────────────────────────────────────────────
    if yolo_verified is not None and box_xyxy is not None:
        x1, y1, x2, y2 = (int(v) for v in box_xyxy)

        if yolo_verified:
            # YOLO confirmed — green tick overlay
            color = (0, 255, 0)
            label = f"YOLO OK  {yolo_score:.2f}"
        else:
            # YOLO failed — red cross overlay
            color = (0, 60, 255)
            label = "YOLO FAIL"

        # draw thick border on bbox
        cv2.rectangle(mask_bgr, (x1-2, y1-2), (x2+2, y2+2), color, 3)
        cv2.putText(mask_bgr, label,
                    (x1, max(y1-10, 14)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1)

    # ── mask score overlay ────────────────────────────────────────────────────
    score     = bw_verifier.last_score
    mask_ok   = bw_verifier.last_ok
    score_col = (0, 255, 0) if mask_ok else (0, 60, 255)

    cv2.putText(mask_bgr,
                f"MASK  dark={score:.2f}  "
                f"{'IN RANGE' if mask_ok else 'OUT OF RANGE'}",
                (8, fh - 36),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, score_col, 1)

    # ── algo state ────────────────────────────────────────────────────────────
    cv2.putText(mask_bgr,
                f"ALGO: {algo_tag}",
                (8, fh - 16),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                (180, 180, 180), 1)

    return mask_bgr
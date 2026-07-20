"""
camera.py  —  Camera / video-file source for the Aim Tracker
===============================================================
Two source types, both wrapped in a background-thread reader so
main.py's tight loop never blocks on I/O:

  1) CSI/MIPI camera (IMX219 on Radxa Dragon Q6A) via libcamera + GStreamer.
     Pipeline is the exact one proven working in radxa_cam.py.
  2) USB/webcam or video file via plain cv2.VideoCapture.

open_source(mode=None) -> (cap, source_label, is_file)
    mode=None     -> live camera (CSI if CAMERA_IS_MIPI else CAMERA_INDEX)
    mode="browse" -> prompts for a video file path, opens it

CameraThread(cap, is_file) wraps `cap` and exposes:
    .read()          -> (ok, frame)   latest frame, non-blocking
    .is_eof()         -> bool          True once a video file hit EOF
    .reset_video()    -> loops file back to frame 0
    .current_pos()    -> int           current frame index (files only)
    .seek(frame_idx)  -> jump to frame (files only)
    .release()        -> stop thread + release capture
"""

import threading
import time

import cv2

from config import WIDTH, HEIGHT, TARGET_FPS, CAMERA_INDEX, CAMERA_IS_MIPI


# ── Frame rotation (driven by the CW/CCW buttons on the Flask page) ────────
_ROTATE_CODES = {
    90:  cv2.ROTATE_90_CLOCKWISE,
    180: cv2.ROTATE_180,
    270: cv2.ROTATE_90_COUNTERCLOCKWISE,
}


def apply_rotation(frame, angle):
    """
    Rotate `frame` by `angle` degrees clockwise (0, 90, 180, or 270).
    angle=0 returns the frame unchanged. For 90/270 the output width and
    height are swapped versus the input, same as cv2.rotate.
    """
    code = _ROTATE_CODES.get(angle % 360)
    if code is None:
        return frame
    return cv2.rotate(frame, code)


# ── CSI/MIPI GStreamer pipeline (matches radxa_cam.py exactly) ─────────────
def _csi_pipeline(width=WIDTH, height=HEIGHT, fps=TARGET_FPS):
    return (
        f"libcamerasrc ! "
        f"video/x-raw,width={width},height={height},framerate={fps}/1 ! "
        f"videoconvert ! "
        f"video/x-raw,format=BGR ! "
        f"appsink drop=true max-buffers=1 sync=false"
    )


def _open_csi_camera():
    cap = cv2.VideoCapture(_csi_pipeline(), cv2.CAP_GSTREAMER)
    if not cap.isOpened():
        raise RuntimeError("Cannot open CSI/MIPI camera (libcamerasrc pipeline)")
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return cap


def _open_usb_camera(index=CAMERA_INDEX):
    cap = cv2.VideoCapture(index)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open USB camera at index {index}")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, HEIGHT)
    cap.set(cv2.CAP_PROP_FPS, TARGET_FPS)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return cap


def _open_video_file(path):
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video file: {path}")
    return cap


def open_source(mode=None):
    """
    Returns (cap, source_label, is_file).

    mode=None     -> live camera. Uses the CSI/libcamera pipeline when
                      CAMERA_IS_MIPI is True (Radxa Q6A default), otherwise
                      falls back to a plain USB VideoCapture(CAMERA_INDEX).
    mode="browse" -> prompts on stdin for a video file path and opens it.
    """
    if mode == "browse":
        path = input("[CAMERA] Enter video file path: ").strip()
        cap = _open_video_file(path)
        return cap, f"file:{path}", True

    if CAMERA_IS_MIPI:
        cap = _open_csi_camera()
        return cap, "CSI (libcamera/IMX219)", False

    cap = _open_usb_camera()
    return cap, f"USB cam idx={CAMERA_INDEX}", False


class CameraThread:
    """
    Background-thread frame grabber. Keeps only the latest frame so the
    main tracking loop never stalls behind a slow camera/decoder — same
    drop-old-frames behavior as radxa_cam.py's appsink (drop=true,
    max-buffers=1), extended here to also support seekable video files.
    """

    def __init__(self, cap, is_file=False):
        self.cap = cap
        self.is_file = is_file

        self._frame = None
        self._ok = False
        self._lock = threading.Lock()
        self._stop = False
        self._eof = False
        self._seek_to = None

        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self):
        while not self._stop:
            if self._seek_to is not None:
                with self._lock:
                    target = self._seek_to
                    self._seek_to = None
                self.cap.set(cv2.CAP_PROP_POS_FRAMES, target)
                self._eof = False

            ok, frame = self.cap.read()

            if not ok:
                if self.is_file:
                    with self._lock:
                        self._eof = True
                        self._ok = False
                    time.sleep(0.01)
                    continue
                else:
                    # transient live-camera read failure — brief backoff, retry
                    time.sleep(0.005)
                    continue

            with self._lock:
                self._frame = frame
                self._ok = True
                self._eof = False

            if not self.is_file:
                # live camera: no need to busy-loop faster than capture itself
                continue

    def read(self):
        with self._lock:
            if self._frame is None:
                return False, None
            return self._ok, self._frame.copy()

    def is_eof(self):
        with self._lock:
            return self._eof

    def reset_video(self):
        if not self.is_file:
            return
        self.seek(0)

    def current_pos(self):
        if not self.is_file:
            return 0
        try:
            return int(self.cap.get(cv2.CAP_PROP_POS_FRAMES))
        except Exception:
            return 0

    def seek(self, frame_idx):
        if not self.is_file:
            return
        with self._lock:
            self._seek_to = int(frame_idx)

    def release(self):
        self._stop = True
        self._thread.join(timeout=1.0)
        try:
            self.cap.release()
        except Exception:
            pass

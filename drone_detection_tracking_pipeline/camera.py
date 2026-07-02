"""Camera and video source handling."""

import os
import platform
import threading
import time

import cv2

from config import WIDTH, HEIGHT, TARGET_FPS, CAMERA_INDEX
from libcamera_source import LibcameraCapture


def _browse_video_file():
    try:
        import tkinter as tk
        from tkinter import filedialog

        root = tk.Tk()
        root.withdraw()
        root.attributes("-topmost", True)
        path = filedialog.askopenfilename(
            title="Select video file",
            filetypes=[
                ("Video files", "*.mp4 *.avi *.mov *.mkv *.wmv *.flv *.webm *.ts *.m4v"),
                ("All files", "*.*"),
            ],
        )
        root.destroy()
        return path if path else None
    except Exception as exc:
        print(f"[FILE] tkinter dialog unavailable ({exc})")
        return None


def open_source(source=None, log_fn=None):
    log = log_fn if log_fn is not None else print
    is_win = platform.system() == "Windows"
    is_lin = platform.system() == "Linux"

    def _cfg_cam(cap, label, idx):
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, WIDTH)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, HEIGHT)
        cap.set(cv2.CAP_PROP_FPS, TARGET_FPS)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        for _ in range(5):
            cap.read()
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        log(f"[CAM] {label}: {w}x{h} @ {TARGET_FPS}fps  index={idx}")
        return cap

    if source == "libcamera":
        log(f"[CAM] Opening libcamerasrc @ {WIDTH}x{HEIGHT} {TARGET_FPS}fps")
        cap = LibcameraCapture(width=WIDTH, height=HEIGHT, fps=TARGET_FPS)
        if not cap.isOpened():
            raise RuntimeError(
                "Failed to open libcamerasrc pipeline. Make sure you're running "
                "inside the libcamera devenv (meson devenv -C ~/libcamera/build -- python3 main.py ...)"
            )
        return cap, "Radxa CSI Camera (libcamera)", False

    if source == "browse":
        source = _browse_video_file()
        if not source:
            raise RuntimeError("No file selected in browse dialog")

    if isinstance(source, str) and source.isdigit():
        source = int(source)

    if isinstance(source, str):
        if not os.path.isfile(source):
            raise RuntimeError(f"Video file not found: {source}")
        cap = cv2.VideoCapture(source)
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open video file: {source}")
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps_v = cap.get(cv2.CAP_PROP_FPS) or TARGET_FPS
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        label = os.path.basename(source)
        log(f"[FILE] {label}: {w}x{h} @ {fps_v:.1f}fps  frames={total}")
        return cap, label, True

    cam_idx = CAMERA_INDEX if source is None else int(source)

    if is_win:
        cap = cv2.VideoCapture(cam_idx, cv2.CAP_DSHOW)
        if cap.isOpened():
            return _cfg_cam(cap, "DirectShow", cam_idx), f"Camera[{cam_idx}]", False
        log("[CAM] DirectShow failed — trying default")

    if is_lin:
        cap = cv2.VideoCapture(cam_idx, cv2.CAP_V4L2)
        if cap.isOpened():
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            return _cfg_cam(cap, "V4L2", cam_idx), f"Camera[{cam_idx}]", False
        log("[CAM] V4L2 failed — trying default")

    cap = cv2.VideoCapture(cam_idx)
    if cap.isOpened():
        return _cfg_cam(cap, "Default", cam_idx), f"Camera[{cam_idx}]", False

    for idx in [0, 1, 2]:
        if idx == cam_idx:
            continue
        cap = cv2.VideoCapture(idx)
        if cap.isOpened():
            log(f"[CAM] Opened index {idx} instead of {cam_idx}")
            return _cfg_cam(cap, f"Default[{idx}]", idx), f"Camera[{idx}]", False

    raise RuntimeError(f"Cannot open camera index {cam_idx}")


class CameraThread:
    """Read frames in a background thread and expose the latest one."""

    def __init__(self, cap: cv2.VideoCapture, is_file: bool = False):
        self.cap = cap
        self.is_file = is_file
        self.frame = None
        self.eof = False
        self.lock = threading.Lock()
        self.running = True
        self._seek_to = None
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self):
        fps = self.cap.get(cv2.CAP_PROP_FPS) or 30.0
        delay = 1.0 / max(fps, 1.0) if self.is_file else 0.0

        while self.running:
            with self.lock:
                seek_pos = self._seek_to
                if seek_pos is not None:
                    self._seek_to = None

            if seek_pos is not None:
                try:
                    self.cap.set(cv2.CAP_PROP_POS_FRAMES, int(seek_pos))
                except Exception:
                    pass
                with self.lock:
                    self.frame = None
                    self.eof = False
                try:
                    self.cap.grab()
                except Exception:
                    pass

            ret, frame = self.cap.read()
            if not ret or frame is None:
                if self.is_file:
                    with self.lock:
                        self.eof = True
                    while self.running and self.eof:
                        time.sleep(0.05)
                    continue
                time.sleep(0.002)
                continue

            f = frame[:, :, :3] if (frame.ndim == 3 and frame.shape[2] == 4) else frame
            with self.lock:
                self.frame = f
                self.eof = False

            if delay:
                time.sleep(delay)

    def read(self):
        with self.lock:
            return (self.frame is not None), (self.frame.copy() if self.frame is not None else None)

    def is_eof(self) -> bool:
        with self.lock:
            return self.eof

    def seek(self, frame_number: int):
        if not self.is_file:
            return
        with self.lock:
            self._seek_to = int(frame_number)
            self.frame = None
            self.eof = False

    def current_pos(self) -> int:
        return int(self.cap.get(cv2.CAP_PROP_POS_FRAMES))

    def reset_video(self):
        self.seek(0)

    def release(self):
        self.running = False
        with self.lock:
            self.eof = False
        self._thread.join(timeout=2.0)
        try:
            self.cap.release()
        except Exception:
            pass"""Camera and video source handling."""



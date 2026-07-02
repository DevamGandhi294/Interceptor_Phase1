"""GStreamer/libcamera camera source.

Wraps libcamerasrc via GStreamer's Python bindings (PyGObject) and exposes
a cv2.VideoCapture-like interface (.read(), .get(), .set(), .release(),
.isOpened()) so it can be dropped straight into camera.py's open_source()
and used by CameraThread / main.py without any other changes.

Needed because cv2.VideoCapture(pipeline, cv2.CAP_GSTREAMER) requires an
OpenCV build with GStreamer support compiled in, which this board's OpenCV
does not have. This bypasses that entirely.

Must be run inside the environment that makes `gst-launch-1.0` able to find
the libcamerasrc plugin (e.g. `meson devenv -C ~/libcamera/build -- python3 main.py ...`,
or with that devenv's env vars sourced into the current shell first).
"""

import threading
import time

import gi

gi.require_version("Gst", "1.0")
from gi.repository import Gst, GLib

import numpy as np
import cv2

_GST_INITIALIZED = False


def _ensure_gst_init():
    global _GST_INITIALIZED
    if not _GST_INITIALIZED:
        Gst.init(None)
        _GST_INITIALIZED = True


class LibcameraCapture:
    """Drop-in replacement for cv2.VideoCapture backed by libcamerasrc."""

    def __init__(self, width=1280, height=720, camera_name=None, fps=30, start_timeout=5.0):
        _ensure_gst_init()

        self.width = width
        self.height = height
        self._fps = fps
        self._frame = None
        self._lock = threading.Lock()
        self._callback_count = 0
        self._last_error = None
        self._opened = False

        cam_clause = f'camera-name="{camera_name}" ' if camera_name else ""
        pipeline_str = (
            f"libcamerasrc {cam_clause}! "
            f"video/x-raw,width={width},height={height} ! "
            "videoconvert ! video/x-raw,format=BGR ! "
            "queue max-size-buffers=2 leaky=downstream ! "
            "appsink name=sink emit-signals=true drop=true sync=false max-buffers=1"
        )
        print(f"[LIBCAM] pipeline: {pipeline_str}")

        self.pipeline = Gst.parse_launch(pipeline_str)

        bus = self.pipeline.get_bus()
        bus.add_signal_watch()
        bus.connect("message", self._on_bus_message)

        sink = self.pipeline.get_by_name("sink")
        sink.connect("new-sample", self._on_new_sample)

        self._glib_loop = GLib.MainLoop()
        self._glib_thread = threading.Thread(target=self._glib_loop.run, daemon=True)
        self._glib_thread.start()

        ret = self.pipeline.set_state(Gst.State.PLAYING)
        if ret == Gst.StateChangeReturn.FAILURE:
            print(f"[LIBCAM] pipeline failed to start: {self._last_error}")
            return

        state_ret, state, pending = self.pipeline.get_state(int(start_timeout * Gst.SECOND))
        if state != Gst.State.PLAYING:
            print(f"[LIBCAM] pipeline stuck at {state.value_nick} (error: {self._last_error})")
            return

        # Wait for the first real frame so isOpened() reflects reality.
        t0 = time.time()
        while self._callback_count == 0 and time.time() - t0 < start_timeout:
            time.sleep(0.02)

        self._opened = self._callback_count > 0
        if self._opened:
            print(f"[LIBCAM] opened OK — first frame received ({width}x{height})")
        else:
            print("[LIBCAM] no frames received within timeout — treating as not opened")

    def _on_bus_message(self, bus, message):
        if message.type == Gst.MessageType.ERROR:
            err, debug = message.parse_error()
            self._last_error = f"{err} | {debug}"
            print(f"[LIBCAM][ERROR] {err}  debug={debug}")

    def _on_new_sample(self, sink):
        sample = sink.emit("pull-sample")
        if sample is None:
            return Gst.FlowReturn.ERROR

        buf = sample.get_buffer()
        ok, mapinfo = buf.map(Gst.MapFlags.READ)
        if not ok:
            return Gst.FlowReturn.OK

        expected_size = self.width * self.height * 3
        if mapinfo.size != expected_size:
            print(f"[LIBCAM] size mismatch: got {mapinfo.size}, expected {expected_size}")
            buf.unmap(mapinfo)
            return Gst.FlowReturn.OK

        frame = np.frombuffer(mapinfo.data, dtype=np.uint8).reshape((self.height, self.width, 3))
        with self._lock:
            self._frame = frame.copy()
            self._callback_count += 1
        buf.unmap(mapinfo)
        return Gst.FlowReturn.OK

    # --- cv2.VideoCapture-compatible interface ---

    def isOpened(self):
        return self._opened

    def read(self):
        with self._lock:
            if self._frame is None:
                return False, None
            return True, self._frame.copy()

    def get(self, prop_id):
        if prop_id == cv2.CAP_PROP_FPS:
            return float(self._fps)
        if prop_id == cv2.CAP_PROP_FRAME_WIDTH:
            return float(self.width)
        if prop_id == cv2.CAP_PROP_FRAME_HEIGHT:
            return float(self.height)
        if prop_id == cv2.CAP_PROP_FRAME_COUNT:
            return 0.0  # live source, not a file
        if prop_id == cv2.CAP_PROP_POS_FRAMES:
            with self._lock:
                return float(self._callback_count)
        return 0.0

    def set(self, prop_id, value):
        # libcamerasrc pipeline is fixed at construction time; nothing to configure live.
        return False

    def release(self):
        try:
            self.pipeline.set_state(Gst.State.NULL)
        except Exception:
            pass
        try:
            self._glib_loop.quit()
        except Exception:
            pass
        self._opened = False

    @property
    def callback_count(self):
        return self._callback_count

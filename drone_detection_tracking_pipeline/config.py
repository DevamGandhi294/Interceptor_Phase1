"""Shared constants for the drone detection and tracking pipeline."""

import os
from pathlib import Path
import platform as _platform

_IS_WIN = _platform.system() == "Windows"
_IS_LIN = _platform.system() == "Linux"

PROJECT_ROOT = Path(__file__).resolve().parent
MODELS_DIR = PROJECT_ROOT / "models"

# Camera / display
WIDTH = 640
HEIGHT = 480
TARGET_FPS = 30
CAMERA_INDEX = 1
HEADLESS = False

# Models
YOLO_MODEL = str(MODELS_DIR / "phase1.onnx")
YOLO_QNN_MODEL = str(MODELS_DIR / "best1_qnn.onnx")
QNN_BACKEND_LIB = "libQnnHtp.so"
YOLO_INPUT_SIZE = 640
YOLO_CONFIDENCE = 0.18
YOLO_NMS_IOU = 0.40
YOLO_TILE_OVERLAP = 0.25
YOLO_TILE_MIN_SIZE = 320

NANO_MODEL_BACKBONE = str(MODELS_DIR / "nanotrack_backbone_sim.onnx")
NANO_MODEL_HEAD = str(MODELS_DIR / "nanotrack_head_sim.onnx")

# QNN is opt-in because most local Linux machines do not have the provider or
# external-data bundle required by the accelerated model.
USE_NPU = _IS_LIN and os.getenv("ENABLE_QNN", "0") == "1"
TRACKER_MODE = "nano"

# Detection / tracking thresholds
YOLO_VERIFY_EVERY = 12
ROI_EXPAND_FACTOR = 2.0
SCAN_CONF = 0.35
LOCKED_CONF = 0.15
CONFIRM_FRAMES = 8
CONFIRM_MAX_JUMP = 40
REACQUIRE_SECONDS = 1.0
MAX_COAST_FRAMES = 15
MATCH_DIST = 150
EMA_POS_ALPHA = 0.35
EMA_SIZE_ALPHA = 0.25
MEDIAN_WINDOW = 5

# NanoTrack smoothing
NANO_EMA_POS_ALPHA = 0.35
NANO_EMA_SIZE_ALPHA = 0.20
NANO_MEDIAN_WINDOW = 5
VEL_HISTORY = 5
VEL_HIGH_THRESHOLD = 40
SCALE_DRIFT_RATIO = 1.8
RESEED_EVERY = 60

# Re-ID
TEMPLATE_BANK_SIZE = 10
TEMPLATE_SIMILARITY_THR = 0.55
ADAPTIVE_THR_FACTOR = 0.85
MIN_TEMPLATES_ADAPTIVE = 5
MIN_BBOX_SIZE = 16
BBOX_STABLE_RATIO = 0.25
TEMPLATE_SAVE_N = 15
REID_CHECK_EVERY = 20

# B&W verifier
BW_DARK_THRESHOLD = 80
BW_BLOB_MIN_AREA = 4
BW_BLOB_MAX_AREA = 800
BW_ISOLATION_MIN_DIST = 120
BW_ASPECT_MAX = 3.0
BW_MATCH_IOU = 0.05
BW_USE_SUGGESTION = True
BW_CHECK_EVERY = 10
BW_FAIL_TOLERANCE = 3
BW_MOTION_CHECK_N = 5

# Motion gating
MOTION_DIFF_THRESHOLD = 8.0
BLUR_SHARP_THRESHOLD = 20
MOTION_SUPPRESS_FRAMES = 5


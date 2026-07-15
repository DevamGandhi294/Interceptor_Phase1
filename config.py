"""
config.py  —  Shared constants for the Aim Tracker system
==========================================================
Two modes:
  Windows dev machine  → USE_NPU=False, CPU ONNX
  Radxa Dragon Q6A     → USE_NPU=True,  QNN Hexagon NPU
"""

import platform as _platform

_IS_WIN = _platform.system() == "Windows"
_IS_LIN = _platform.system() == "Linux"


# ── Camera ────────────────────────────────────────────────────────────────────
WIDTH        = 640
HEIGHT       = 480
TARGET_FPS   = 30
CAMERA_INDEX = 19 if _IS_LIN else 1   # 19 on Radxa, 1 on Windows

# ── Serial / FC ───────────────────────────────────────────────────────────────
PORT = "COM3"      if _IS_WIN else "/dev/ttyACM0"
BAUD = 115200

# ── ELRS CRSF receiver ────────────────────────────────────────────────────────
CRSF_PORT = "COM4" if _IS_WIN else "/dev/ttyAMA0"
CRSF_BAUD = 420000

# ── Motor index mapping ───────────────────────────────────────────────────────
M1 = 0; M2 = 1; M3 = 2; M4 = 3
MOTOR_STOP = 1000
MOTOR_RUN  = 1200

# ── RC Override ───────────────────────────────────────────────────────────────
RC_CENTER           = 1500
RC_OFFSET           = 60
RC_MIN_OFFSET       = 15
RC_MAX_OFFSET       = 100
RC_MAX_PX_X         = WIDTH  // 2
RC_MAX_PX_Y         = HEIGHT // 2
RC_FOLLOW_CHANNEL   = 8
RC_FOLLOW_THRESHOLD = 1700
RC_AUTO_THROTTLE    = 1500

# ── Auto-follow trigger ───────────────────────────────────────────────────────
AUTO_TRIGGER_CH  = 8
AUTO_TRIGGER_THR = 1700

# ── Auto-mode RC outputs ──────────────────────────────────────────────────────
AUTO_PITCH_PWM  = 1600
YAW_MAX_OFFSET  = 350
YAW_TIMEOUT_S   = 0.5
THR_MAX_OFFSET  = 290
THR_MIN_SAFE    = 900
THR_MAX_SAFE    = 2000

# ── Target area Z-axis control ────────────────────────────────────────────────
TARGET_BOX_AREA  = 6000
KP_Z             = 0.08
Z_DEADZONE       = 500
Z_MAX_CORRECTION = 300

# ── HUD colours (BGR) ─────────────────────────────────────────────────────────
AIM_COLOR       = (0,   255,   0)
LOCK_COLOR      = (0,    60, 255)
CMD_COLOR       = (0,   220, 255)
FPS_COLOR       = (180, 255,   0)
DEAD_ZONE_COLOR = (60,   60,  60)
WARN_COLOR      = (0,    80, 255)
FC_COLOR        = (200, 200,  50)
ARMED_COLOR     = (0,   255,   0)
DISARMED_COLOR  = (0,    60, 255)

# ── Tracking ROI ──────────────────────────────────────────────────────────────
DEAD_ZONE_W  = 60
DEAD_ZONE_H  = 60
TRACK_HALF_W = 80
TRACK_HALF_H = 80

# ── Detection thresholds ──────────────────────────────────────────────────────
SCAN_CONF    = 0.35
LOCKED_CONF  = 0.15

# ── Verification ─────────────────────────────────────────────────────────────
CONFIRM_FRAMES    = 8
CONFIRM_MAX_JUMP  = 40
REACQUIRE_SECONDS = 1.0

# ── EMA smoothing ─────────────────────────────────────────────────────────────
EMA_POS_ALPHA  = 0.35
EMA_SIZE_ALPHA = 0.25
MEDIAN_WINDOW  = 5

# ── Lost / coast handling ─────────────────────────────────────────────────────
MAX_COAST_FRAMES = 15
MATCH_DIST       = 150

# ── Kalman ────────────────────────────────────────────────────────────────────
KALMAN_TAKEOVER_FRAMES = 20

# ── NPU (Qualcomm QCS6490 / Hexagon) ─────────────────────────────────────────
USE_NPU         = _IS_LIN   # auto True on Radxa, False on Windows

# ── Team's NPU model — fill this in when team shares the bin ─────────────────
QNN_MODEL       = "models/phase1_qnn.bin"   # ← team's compiled QNN binary
QNN_BACKEND_LIB = "libQnnHtp.so"            # ← Hexagon backend (on Radxa)

# ── CPU fallback model (Windows dev / when NPU unavailable) ──────────────────
YOLO_CPU_MODEL  = "phase1.onnx"             # ← plain ONNX for CPU

# ── Detection params ──────────────────────────────────────────────────────────
DET_CONF       = 0.25
DET_NMS_IOU    = 0.45
DET_INPUT_SIZE = 640

# legacy aliases
RKNN_MODEL      = QNN_MODEL
RKNN_CORE_MASK  = ""
YOLO_QNN_MODEL  = QNN_MODEL

# ── Runtime ───────────────────────────────────────────────────────────────────
HEADLESS         = _IS_LIN   # headless on Radxa (use Flask), window on Windows
ENABLE_DRONE     = False
ENABLE_FC_OUTPUT = False

# ── BlackBox ──────────────────────────────────────────────────────────────────
BLACKBOX_DIR     = "blackbox"
BLACKBOX_FPS     = 30
BLACKBOX_MAX_MIN = 10

# ── FlightLogger ──────────────────────────────────────────────────────────────
FLIGHT_LOG_DIR      = "logs"
FLIGHT_LOG_INTERVAL = 1

# ── YOLO verification ─────────────────────────────────────────────────────────
YOLO_VERIFY_EVERY = 20
ROI_EXPAND_FACTOR = 1.5

# ── NanoTrack model paths ─────────────────────────────────────────────────────
NANO_MODEL_BACKBONE = "models/nanotrack_backbone_sim.onnx"
NANO_MODEL_HEAD     = "models/nanotrack_head_sim.onnx"

# ── NanoTrack EMA smoothing ───────────────────────────────────────────────────
NANO_EMA_POS_ALPHA  = 0.35
NANO_EMA_SIZE_ALPHA = 0.20
NANO_MEDIAN_WINDOW  = 5

# ── Re-ID template bank ───────────────────────────────────────────────────────
TEMPLATE_BANK_SIZE      = 10
TEMPLATE_SIMILARITY_THR = 0.55
TEMPLATE_SAVE_N         = 15
REID_CHECK_EVERY        = 20

# ── Fix 1: template quality filter ───────────────────────────────────────────
MIN_BBOX_SIZE     = 16
BBOX_STABLE_RATIO = 0.25

# ── Fix 2: periodic re-seed ───────────────────────────────────────────────────
RESEED_EVERY = 60

# ── Fix 3: adaptive Re-ID threshold ──────────────────────────────────────────
ADAPTIVE_THR_FACTOR    = 0.85
MIN_TEMPLATES_ADAPTIVE = 5

# ── Fix 4: velocity ───────────────────────────────────────────────────────────
VEL_HISTORY        = 5
VEL_HIGH_THRESHOLD = 40

# ── Fix 5: scale drift ────────────────────────────────────────────────────────
SCALE_DRIFT_RATIO = 1.8

# ── Tracker mode ──────────────────────────────────────────────────────────────
TRACKER_MODE = "nano"

# ── B&W mask ──────────────────────────────────────────────────────────────────
BW_DARK_THRESHOLD     = 80
BW_DARK_RATIO_MIN     = 0.08
BW_DARK_RATIO_MAX     = 0.65
BW_CHECK_EVERY        = 10
BW_FAIL_TOLERANCE     = 3
BW_BLOB_MIN_AREA      = 4
BW_BLOB_MAX_AREA      = 800
BW_ISOLATION_MIN_DIST = 120
BW_ASPECT_MAX         = 3.0
BW_MATCH_IOU          = 0.05
BW_MOTION_CHECK_N     = 5

# ── Motion suppression ────────────────────────────────────────────────────────
MOTION_DIFF_THRESHOLD  = 8.0
BLUR_SHARP_THRESHOLD   = 20
MOTION_SUPPRESS_FRAMES = 5

BW_DETECT_CONFIRM_FRAMES = 5
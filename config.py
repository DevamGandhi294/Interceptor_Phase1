"""
config.py  —  Shared constants for the Aim Tracker system
All magic numbers live here. No logic, no imports (besides platform).
"""

import platform as _platform

_IS_WIN = _platform.system() == "Windows"
_IS_LIN = _platform.system() == "Linux"


# ── Camera ────────────────────────────────────────────────────────────────────
WIDTH        = 640
HEIGHT       = 480
TARGET_FPS   = 60
CAMERA_INDEX = 1

# CSI/MIPI camera (IMX219 via libcamera, matches radxa_cam.py's pipeline).
# True  -> open via GStreamer libcamerasrc pipeline (Radxa Q6A CSI cam)
# False -> open via plain cv2.VideoCapture(CAMERA_INDEX) (USB webcam / index)
CAMERA_IS_MIPI = _IS_LIN

# ── Serial / FC ───────────────────────────────────────────────────────────────
PORT = "COM3"      if _IS_WIN else "/dev/ttyUSB0"
BAUD = 115200

# ── NanoTrack model paths ─────────────────────────────────────────────────────
NANO_MODEL_BACKBONE = "models/nanotrack_backbone_sim.onnx"
NANO_MODEL_HEAD     = "models/nanotrack_head_sim.onnx"

# ── NanoTrack EMA smoothing ───────────────────────────────────────────────────
NANO_EMA_POS_ALPHA  = 0.35
NANO_EMA_SIZE_ALPHA = 0.25
NANO_MEDIAN_WINDOW  = 5

# ── ELRS CRSF receiver ────────────────────────────────────────────────────────
CRSF_PORT = "COM4" if _IS_WIN else "/dev/ttyMSM0"
CRSF_BAUD = 420000

# ── Motor index mapping (SpeedyBee F405 V3) ───────────────────────────────────
M1 = 0   # Front-Left
M2 = 1   # Front-Right
M3 = 2   # Rear-Left
M4 = 3   # Rear-Right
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

# ══════════════════════════════════════════════════════════════════════════════
#  AUTO-MODE RC OUTPUTS  (STATE 3 — ML control)
#  Current vertical mode:  dx -> YAW (left/right) , dy -> PITCH (up/down)
#  Throttle is held at the pilot's base throttle captured at the moment of lock.
# ══════════════════════════════════════════════════════════════════════════════

# Legacy fixed forward-lean — NOT used while dy drives pitch. Kept for reference.
AUTO_PITCH_PWM  = 1600

# How long a target lock stays "fresh" before ML releases control (seconds).
YAW_TIMEOUT_S   = 0.5

# ── Yaw control  (dx -> left / right) ─────────────────────────────────────────
# Max yaw swing away from center (1500). Bigger = faster/sharper turns.
YAW_MAX_OFFSET  = 350

# ── Pitch control  (dy -> up / down)  ← ACTIVE vertical axis ───────────────────
# Max pitch swing away from center (1500). Bigger = faster climb/dive chase.
PITCH_MAX_OFFSET = 300

# ── Throttle control  (held at pilot base in pitch mode) ──────────────────────
# THR_MAX_OFFSET is only used if you switch dy back to throttle control.
THR_MAX_OFFSET  = 290
THR_MIN_SAFE    = 900     # throttle hard floor (safety clamp)
THR_MAX_SAFE    = 2000    # throttle hard ceiling (safety clamp)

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
SCAN_CONF    = 0.35    # confidence to FIND / accept a new drone detection
LOCKED_CONF  = 0.15    # (kept for gui.py compat — DeepSort uses SCAN_CONF only)

# ── Verification (scan → verify → lock) ──────────────────────────────────────
# These were used by the old NanoTrack pipeline.
# DeepSort's n_init (DEEPSORT_N_INIT) replaces CONFIRM_FRAMES.
CONFIRM_FRAMES   = 8
CONFIRM_MAX_JUMP = 40
REACQUIRE_SECONDS = 1.0

# ── EMA box smoothing ─────────────────────────────────────────────────────────
# Kept for gui.py / any remaining EMA references.
EMA_POS_ALPHA  = 0.35
EMA_SIZE_ALPHA = 0.25
MEDIAN_WINDOW  = 5

# ── Lost / coast handling ─────────────────────────────────────────────────────
MAX_COAST_FRAMES = 15   # kept for gui.py compat — DeepSort uses DEEPSORT_MAX_AGE
MATCH_DIST       = 150

# ── Kalman ────────────────────────────────────────────────────────────────────
KALMAN_TAKEOVER_FRAMES = 20

# ── NPU / RADXA (qai_appbuilder / QNN HTP) ────────────────────────────────────
USE_NPU              = _IS_LIN
YOLO_MODEL_NAME      = "phase1"
YOLO_QNN_MODEL_BIN   = "models/phase1_qnn.bin"
QNN_BACKEND_LIB_PATH = "/home/radxa/qairt/2.42.0.251225/lib/aarch64-oe-linux-gcc11.2/libQnnHtp.so"
QNN_SYSTEM_LIB_PATH  = "/home/radxa/qairt/2.42.0.251225/lib/aarch64-oe-linux-gcc11.2/libQnnSystem.so"
QNN_RUNTIME          = "Htp"

# YOLO output tensor shapes (must match the compiled .bin export)
YOLO_INPUT_SIZE      = 640
YOLO_NUM_ANCHORS     = 8400   # boxes:(4,8400)  scores:(8400,)

# ── Runtime ───────────────────────────────────────────────────────────────────
HEADLESS         = True    # no cv2.imshow / no Qt / no xcb display needed
ENABLE_DRONE     = True
ENABLE_FC_OUTPUT = True

# ── Flask streaming ───────────────────────────────────────────────────────────
ENABLE_FLASK_STREAM = True
FLASK_HOST           = "0.0.0.0"
FLASK_PORT           = 5000

# ── BlackBox recording ────────────────────────────────────────────────────────
BLACKBOX_DIR     = "~/Yolo_Npu/Interceptor_Phase1/blackbox"
BLACKBOX_FPS     = 30
BLACKBOX_MAX_MIN = 30

# ── FlightLogger ──────────────────────────────────────────────────────────────
FLIGHT_LOG_DIR      = "logs"
FLIGHT_LOG_INTERVAL = 1

# ── YOLO verification ─────────────────────────────────────────────────────────
YOLO_VERIFY_EVERY = 20
ROI_EXPAND_FACTOR = 1.5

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

# ── Fix 4: velocity / fast move ──────────────────────────────────────────────
VEL_HISTORY        = 5
VEL_HIGH_THRESHOLD = 40

# ── Fix 5: scale drift detection ─────────────────────────────────────────────
SCALE_DRIFT_RATIO = 1.8

# ── Tracker mode ──────────────────────────────────────────────────────────────
# "deepsort" — NPU detector + DeepSort (active)
# "ema"      — original YOLO+EMA (legacy fallback, not loaded by main.py)
TRACKER_MODE = "deepsort"

# ── DeepSORT parameters ───────────────────────────────────────────────────────
# max_age: frames a track can be absent before DeepSort deletes it.
#          Higher = longer coasting through occlusion, but also slower to
#          drop a false track. 30 frames @ 30fps = 1 second coast window.
DEEPSORT_MAX_AGE = 30

# n_init: confirmed detections required before a track becomes "confirmed".
#         2 = fast lock-on (drone may only be in frame briefly).
#         Increase to 3-5 if you see false locks on noise.
DEEPSORT_N_INIT = 2

# nms_max_overlap: IoU threshold for DeepSort's internal NMS.
#                  1.0 = disabled (our NPU detector already runs NMS).
DEEPSORT_NMS_MAX_OVERLAP = 1.0

# max_cosine_distance: appearance gating threshold.
#                      We use a dummy embedding (no real appearance features),
#                      so this threshold is never actually hit — matching is
#                      purely motion/IoU. Set to 1.0 to make it a no-op.
DEEPSORT_MAX_COSINE_DIST = 1.0

# nn_budget: max appearance vectors stored per track. None = unlimited.
#            Irrelevant when using dummy embeddings.
DEEPSORT_NN_BUDGET = None

# min_box_size: detections smaller than this (px) are filtered before
#               passing to DeepSort. Rejects sub-pixel noise.
DEEPSORT_MIN_BOX_SIZE = 8

# auto_lock: if True, DeepSortTracker locks onto the highest-confidence
#            confirmed track automatically — no Flask tap/drag needed.
#            Set False to require a manual selection every time.
DEEPSORT_AUTO_LOCK = True

# ── ReID extras ───────────────────────────────────────────────────────────────
ENABLE_REID_EXTRAS = False   # True = ReID confirm + velocity + scale-drift

# ══════════════════════════════════════════════════════════════════════════════
#  CH8 THREE-STATE MODE SWITCH
#    CH8 < TRACK_LOW                 -> STATE 1  (detection OFF, pilot flies)
#    TRACK_LOW <= CH8 <= TRACK_HIGH  -> STATE 2  (detection ON: find & verify)
#    CH8 > TRACK_HIGH                -> STATE 3  (auto tracking / ML control)
# ══════════════════════════════════════════════════════════════════════════════
MODE_SWITCH_CH = 8          # which RC channel selects the mode (1-based)
TRACK_LOW      = 1400       # state 1 -> state 2 boundary
TRACK_HIGH     = 1600       # state 2 -> state 3 boundary

# ── State names shown on the Flask HUD (rename freely) ────────────────────────
STATE1_NAME      = "STANDBY"              # CH8 < 1400
STATE2_NAME      = "SEARCHING"            # 1400-1600, looking for target
STATE3_LOCK_NAME = "ENGAGED - LOCK"       # >1600, target locked, ML flying
STATE3_WAIT_NAME = "ENGAGED - NO TARGET"  # >1600, waiting for a lock

# ── State colours on the HUD (BGR, OpenCV) ────────────────────────────────────
STATE1_COLOR      = (180, 180, 180)   # grey   — standby
STATE2_COLOR      = (0,   220, 255)   # yellow — searching
STATE3_LOCK_COLOR = (0,   255,   0)   # green  — locked / engaged
STATE3_WAIT_COLOR = (0,    80, 255)   # red    — engaged but no target

"""
config.py  —  Shared constants for the Aim Tracker system
All magic numbers live here. No logic, no imports.
"""

import platform as _platform

_IS_WIN = _platform.system() == "Windows"
_IS_LIN = _platform.system() == "Linux"


# ── Camera ────────────────────────────────────────────────────────────────────
WIDTH        = 640
HEIGHT       = 480
TARGET_FPS   = 30
CAMERA_INDEX = 1

# ── Serial / FC ───────────────────────────────────────────────────────────────
PORT = "COM3"      if _IS_WIN else "/dev/ttyACM0"
BAUD = 115200

# ── ELRS CRSF receiver ────────────────────────────────────────────────────────
CRSF_PORT = "COM4" if _IS_WIN else "/dev/ttyAMA0"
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
SCAN_CONF    = 0.35    # confidence to FIND a new drone
LOCKED_CONF  = 0.15    # confidence to KEEP a locked drone

# ── Verification (scan → verify → lock) ──────────────────────────────────────
CONFIRM_FRAMES   = 8     # frames candidate must persist before auto-lock
CONFIRM_MAX_JUMP = 40    # max px candidate can move between verify frames
REACQUIRE_SECONDS = 1.0  # coast window before rescan

# ── EMA box smoothing (EMA mode) ──────────────────────────────────────────────
EMA_POS_ALPHA  = 0.35
EMA_SIZE_ALPHA = 0.25
MEDIAN_WINDOW  = 5

# ── Lost / coast handling ─────────────────────────────────────────────────────
MAX_COAST_FRAMES = 15   # frames to coast before rescan
MATCH_DIST       = 150  # max px from last box to associate a detection

# ── Kalman ────────────────────────────────────────────────────────────────────
KALMAN_TAKEOVER_FRAMES = 20   # YOLO fail frames before Kalman takes over

# ── NPU / RADXA ───────────────────────────────────────────────────────────────
USE_NPU         = _IS_LIN
YOLO_QNN_MODEL  = "models/best1_qnn.onnx"
QNN_BACKEND_LIB = "libQnnHtp.so"

# ── Runtime ───────────────────────────────────────────────────────────────────
HEADLESS         = False
ENABLE_DRONE     = False
ENABLE_FC_OUTPUT = False

# ── BlackBox recording ────────────────────────────────────────────────────────
BLACKBOX_DIR     = "~/Downloads/blackbox"
BLACKBOX_FPS     = 30
BLACKBOX_MAX_MIN = 10

# ── FlightLogger ──────────────────────────────────────────────────────────────
FLIGHT_LOG_DIR      = "logs"
FLIGHT_LOG_INTERVAL = 1

# ── YOLO verification ────────────────────────────────────────────────────────
YOLO_VERIFY_EVERY = 20    # run YOLO ROI verify every N frames while tracking
ROI_EXPAND_FACTOR = 1.5   # expand bbox by this factor for ROI scan

# ── NanoTrack model paths ─────────────────────────────────────────────────────
NANO_MODEL_BACKBONE = "models/nanotrack_backbone_sim.onnx"
NANO_MODEL_HEAD     = "models/nanotrack_head_sim.onnx"

# ── NanoTrack EMA smoothing ───────────────────────────────────────────────────
NANO_EMA_POS_ALPHA  = 0.35   # position blend (lower = smoother)
NANO_EMA_SIZE_ALPHA = 0.20   # size blend     (lower = steadier)
NANO_MEDIAN_WINDOW  = 5      # median over last N raw boxes

# ── Re-ID template bank ───────────────────────────────────────────────────────
TEMPLATE_BANK_SIZE      = 10    # max stored Re-ID vectors
TEMPLATE_SIMILARITY_THR = 0.55  # cosine similarity base threshold
TEMPLATE_SAVE_N         = 15    # try_save() every N frames while NANO LIVE
REID_CHECK_EVERY        = 20    # verify() every N frames while NANO LIVE

# ── Fix 1: template quality filter ───────────────────────────────────────────
MIN_BBOX_SIZE    = 16     # min bbox side in px to allow template save
BBOX_STABLE_RATIO = 0.25  # max bbox area change ratio between frames

# ── Fix 2: periodic re-seed ───────────────────────────────────────────────────
RESEED_EVERY = 60         # re-seed NanoTrack every N frames if Re-ID ok

# ── Fix 3: adaptive Re-ID threshold ──────────────────────────────────────────
ADAPTIVE_THR_FACTOR    = 0.85   # dynamic_thr = mean_internal_sim × this
MIN_TEMPLATES_ADAPTIVE = 5      # need at least N templates to go adaptive

# ── Fix 4: velocity / fast move ──────────────────────────────────────────────
VEL_HISTORY        = 5    # frames to average velocity over
VEL_HIGH_THRESHOLD = 40   # px/frame considered fast move

# ── Fix 5: scale drift detection ─────────────────────────────────────────────
SCALE_DRIFT_RATIO = 1.8   # bbox area change ratio to trigger re-seed

# ── Tracker mode ──────────────────────────────────────────────────────────────
# "nano" = NanoTrack + Re-ID + 5 fixes  (active)
# "ema"  = original YOLO+EMA            (fallback)
TRACKER_MODE = "nano"

# ── B&W sky mask verifier ─────────────────────────────────────────────────────
# Pixels below this brightness = dark object (drone against sky)
# Sky is bright (~200+), drone is dark (~30-80)
# Lower value = only very dark objects count
# Higher value = more pixels count as dark (may include clouds)
BW_DARK_THRESHOLD  = 80     # 0-255, tune based on your sky brightness

# Expected fraction of bbox that should be dark object
# Too low (0.0-0.08) = tracking empty sky (drifted off drone)
# Too high (0.65-1.0) = tracking a building/tree (dark background)
# Drone in sky should be 8%-65% of bbox area
BW_DARK_RATIO_MIN  = 0.08   # below this = no drone in bbox
BW_DARK_RATIO_MAX  = 0.65   # above this = wrong object (dark background)

# ── B&W mask check timing ─────────────────────────────────────────────────────
# Check mask every N frames (not every frame — avoids single-frame false rescue)
BW_CHECK_EVERY    = 10    # run mask check every N frames

# How many CONSECUTIVE mask failures before triggering rescue
# Single cloud passing = 1 fail → ignored
# Drone actually drifted = multiple fails → rescue triggered
BW_FAIL_TOLERANCE = 3     # rescue only after N consecutive mask fails

# ── B&W mask — Method 3: isolated blob detection ──────────────────────────────
BW_DARK_THRESHOLD    = 80    # global dark threshold (sky=bright, drone=dark)
                              # tune: if drone invisible raise to 100-120
                              # if too many false blobs lower to 60

BW_BLOB_MIN_AREA     = 4     # minimum blob area in pixels (noise filter)
BW_BLOB_MAX_AREA      = 800  # maximum blob area in pixels (cloud filter)
                              # drone at distance ~20-200px², cloud = thousands

BW_ISOLATION_MIN_DIST = 120   # drone is more isolated than cloud edges   # min distance to nearest blob to be "isolated"
                              # drone = alone in sky, clouds = grouped together
                              # raise if birds being mistaken for drone

BW_ASPECT_MAX        = 3.0   # tighter aspect ratio filter   # max width/height ratio — filters birds/streaks
                              # drone ≈ square (1.0-1.5), bird = elongated (3+)

BW_MATCH_IOU         = 0.05  # min IoU between blob and tracked bbox
                              # low because drone bbox may be larger than blob

# ── B&W mask check timing ─────────────────────────────────────────────────────
BW_CHECK_EVERY       = 10    # check mask every N frames
BW_FAIL_TOLERANCE    = 3     # consecutive fails before rescue

BW_MOTION_CHECK_N  = 5     # B&W mask check every N frames during motion
# ── Motion suppression (Fix 6) ────────────────────────────────────────────────
MOTION_DIFF_THRESHOLD  = 8.0   # mean frame diff to trigger motion suppress
BLUR_SHARP_THRESHOLD   = 20    # Laplacian variance below this = motion blur
MOTION_SUPPRESS_FRAMES = 5     # cooldown frames after motion ends

BW_DETECT_CONFIRM_FRAMES = 5     # B&W blob must be stable N frames before seeding NanoTrack
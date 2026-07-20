"""
drone/command_sender.py  —  RC + FC bridge with CH8 mode switch
================================================================
CH8 is the master mode selector, read live from the ELRS receiver:

    CH8 <  1400          ->  MANUAL   : RC passthrough, tracker OFF
    1400 <= CH8 <= 1600  ->  MANUAL   : RC passthrough, tracker ON (find & track)
    CH8 >  1600          ->  AUTO     : ML drives FC if target locked
                                        (no lock -> neutral hold)

Data paths (both confirmed working):
    ELRS RC  -> Radxa /dev/ttyMSM0  (CRSFReader)
    Radxa    -> FC   /dev/ttyUSB0   (MSP SET_RAW_RC + telemetry)

Public API (unchanged, so main.py keeps working):
    sender.send_direction(direction, locked, dx, dy, box_area)
    sender.is_follow_active() -> bool
    sender.get_fc_state()     -> dict
    sender.get_throttle()     -> int
    sender.get_sent_channels()-> list[int]  (8)
    sender.get_crsf_channels()-> list[int]  (16)
    sender.get_mode()         -> "MANUAL" | "AUTO"
    sender.request_auto_lock()
    sender.poll_and_clear_auto_lock() -> bool
    sender.set_gui_auto(on)
    sender.close()
"""

import serial
import struct
import threading
import time

from config import (
    ENABLE_FC_OUTPUT, PORT, BAUD, WIDTH, HEIGHT, RC_CENTER,
    AUTO_PITCH_PWM, YAW_MAX_OFFSET, YAW_TIMEOUT_S, PITCH_MAX_OFFSET,
    THR_MAX_OFFSET, THR_MIN_SAFE, THR_MAX_SAFE,
    MODE_SWITCH_CH, TRACK_LOW, TRACK_HIGH,
    STATE1_NAME, STATE2_NAME, STATE3_LOCK_NAME, STATE3_WAIT_NAME,
)
from drone.crsf_reader import CRSFReader
from drone.fc_reader   import FCReader

MSP_SET_RAW_RC = 200

# ── CH8 three-state mode switch ───────────────────────────────────────────────
#   CH8 < TRACK_LOW                 -> STATE 1: MANUAL, tracker OFF
#   TRACK_LOW <= CH8 <= TRACK_HIGH  -> STATE 2: MANUAL, tracker ON (find & verify)
#   CH8 > TRACK_HIGH                -> STATE 3: AUTO, ML drives FC (if locked)
# Thresholds and state names all live in config.py.

# Neutral outputs used in AUTO mode while waiting for a target lock
NEUTRAL_ROLL     = RC_CENTER
NEUTRAL_PITCH    = RC_CENTER
NEUTRAL_YAW      = RC_CENTER
NEUTRAL_THROTTLE = 1000    # throttle low = safe while waiting


def _build_msp(cmd: int, data: bytes = b"") -> bytearray:
    size = len(data)
    checksum = size ^ cmd
    for b in data:
        checksum ^= b
    buf = bytearray(b"$M<")
    buf.append(size)
    buf.append(cmd)
    buf.extend(data)
    buf.append(checksum)
    return buf


class CommandSender:

    def __init__(self, rate_hz: int = 50, verbose: bool = False):
        self._verbose = verbose
        self._period  = 1.0 / rate_hz

        # ── FC serial ──
        self._ser_lock = threading.Lock()
        self._ser      = None
        self.available = False
        try:
            self._ser      = serial.Serial(PORT, BAUD, timeout=0.05)
            self.available = True
            print(f"[SENDER] FC port opened: {PORT} @ {BAUD}")
        except Exception as e:
            print(f"[SENDER] FC port unavailable: {e}")

        # ── ELRS RX ──
        self._crsf = CRSFReader()
        self._crsf.start()

        # ── FC telemetry ──
        self._fcr = None
        if self.available:
            self._fcr = FCReader(self._ser, self._ser_lock, verbose=verbose)
            self._fcr.start()

        # ── Tracker input ──
        self._dx_latest          = 0
        self._dy_latest          = 0
        self._dx_timestamp       = 0.0
        self._tracker_lost       = True
        self._tracker_was_locked = False

        # ── Auto-lock request (GUI / edge) ──
        self._auto_lock_requested = False
        self._lock_req_lock       = threading.Lock()
        self._gui_auto_request    = False

        # ── Mode edge tracking ──
        self._prev_mode_auto = False

        # ── Base throttle captured at lock moment ──
        self._base_throttle = RC_CENTER
        self._base_valid    = False

        # ── Shared outputs ──
        self._last_sent = [RC_CENTER, RC_CENTER, 1000, RC_CENTER,
                           RC_CENTER, RC_CENTER, RC_CENTER, RC_CENTER]
        self._mode      = "MANUAL"
        self._sent_lock = threading.Lock()

        # ── Background loop ──
        self._running = True
        self._thread  = threading.Thread(
            target=self._loop, daemon=True, name="CmdSender")
        self._thread.start()

    # ── PUBLIC API ────────────────────────────────────────────────────────────

    def send_direction(self, direction: str, locked: bool,
                        dx: int, dy: int, box_area: int = 0):
        """Called from the tracker main loop every frame."""
        now = time.time()

        # Lock rising edge -> snapshot pilot throttle as base
        if locked and not self._tracker_was_locked:
            ch = self._crsf.channels()
            if len(ch) >= 3:
                self._base_throttle = ch[2]
                self._base_valid    = True
                print(f"[SENDER] Base throttle captured: {self._base_throttle}")

        # Lock falling edge -> invalidate base
        if not locked and self._tracker_was_locked:
            self._base_valid = False
            print("[SENDER] Base released (lock lost)")

        self._tracker_was_locked = locked

        if locked and direction != "LOST":
            self._dx_latest    = dx
            self._dy_latest    = dy
            self._dx_timestamp = now
            self._tracker_lost = False
        else:
            self._tracker_lost = True

    def _read_ch8(self) -> int:
        ch  = self._crsf.channels()
        idx = MODE_SWITCH_CH - 1
        return ch[idx] if len(ch) > idx else 1000  # default low = MANUAL, tracker off (safe)

    def _is_auto_mode(self) -> bool:
        """State 3: CH8 > TRACK_HIGH -> ML drives the FC. GUI can also force it."""
        return (self._read_ch8() > TRACK_HIGH) or self._gui_auto_request

    def is_tracking_enabled(self) -> bool:
        """State 2 or 3: CH8 >= TRACK_LOW -> tracker should run (find & track).
        Below TRACK_LOW the tracker stays off. GUI auto also enables it."""
        return (self._read_ch8() >= TRACK_LOW) or self._gui_auto_request

    def get_mode(self) -> str:
        with self._sent_lock:
            return self._mode

    def is_follow_active(self) -> bool:
        """True when ML is actively driving the FC (auto mode + fresh lock)."""
        fresh = (time.time() - self._dx_timestamp) <= YAW_TIMEOUT_S
        return (self._is_auto_mode()
                and fresh
                and not self._tracker_lost
                and self._base_valid)

    def request_auto_lock(self):
        with self._lock_req_lock:
            self._auto_lock_requested = True

    def poll_and_clear_auto_lock(self) -> bool:
        with self._lock_req_lock:
            if self._auto_lock_requested:
                self._auto_lock_requested = False
                return True
        return False

    def set_gui_auto(self, on: bool):
        was = self._gui_auto_request
        self._gui_auto_request = bool(on)
        if self._gui_auto_request and not was:
            self.request_auto_lock()

    def get_throttle(self) -> int:
        with self._sent_lock:
            return self._last_sent[2]

    def get_sent_channels(self) -> list:
        with self._sent_lock:
            return list(self._last_sent)

    def get_crsf_channels(self) -> list:
        return self._crsf.channels()

    def get_fc_state(self) -> dict:
        if self._fcr is None:
            return {
                "armed": False, "voltage": 0.0, "motors": [0] * 4,
                "roll": 0.0, "pitch": 0.0, "yaw": 0.0,
                "rc_channels": [], "altitude_m": 0.0, "altitude_cm": 0,
                "variometer": 0, "mah_drawn": 0, "rssi": 0,
                "arm_flags": 0, "last_update": 0.0,
                "gyro_ok": False, "acc_ok": False, "baro_ok": False,
            }
        return self._fcr.get_state()

    def close(self):
        self._running = False
        time.sleep(0.1)
        if self._fcr is not None:
            self._fcr.stop()
        self._crsf.stop()
        if self._ser is not None:
            try:
                self._ser.close()
            except Exception:
                pass
        print("[SENDER] Closed")

    # ── AUTO CALCULATIONS ─────────────────────────────────────────────────────

    def _dx_to_yaw_pwm(self, dx: int) -> int:
        half_w = WIDTH / 2.0
        ratio  = max(-1.0, min(1.0, dx / half_w))
        return int(RC_CENTER + ratio * YAW_MAX_OFFSET)

    def _dy_to_throttle_pwm(self, dy: int, base: int) -> int:
        half_h = HEIGHT / 2.0
        ratio  = max(-1.0, min(1.0, (-dy) / half_h))
        thr    = base + ratio * THR_MAX_OFFSET
        return int(max(THR_MIN_SAFE, min(THR_MAX_SAFE, thr)))

    def _dy_to_pitch_pwm(self, dy: int) -> int:
        """Map vertical pixel error -> pitch PWM.
        Target above center (dy negative) -> pitch forward/up.
        Uses PITCH_MAX_OFFSET around RC_CENTER."""
        half_h = HEIGHT / 2.0
        ratio  = max(-1.0, min(1.0, (-dy) / half_h))
        return int(RC_CENTER + ratio * PITCH_MAX_OFFSET)

    # ── RC FORWARDING LOOP (50 Hz) ────────────────────────────────────────────

    def _loop(self):
        next_tick = time.time()
        while self._running:
            now = time.time()
            if now < next_tick:
                time.sleep(max(0.0, next_tick - now))
            next_tick += self._period

            ch = self._crsf.channels()
            if len(ch) < 8:
                continue

            roll, pilot_pitch, pilot_throttle, pilot_yaw = ch[0], ch[1], ch[2], ch[3]
            ch5, ch6, ch7, ch8 = ch[4], ch[5], ch[6], ch[7]

            auto_mode = self._is_auto_mode()
            tracking  = self.is_tracking_enabled()

            # Mode-change edge -> request a fresh lock when entering AUTO
            if auto_mode and not self._prev_mode_auto:
                self.request_auto_lock()
                print("[SENDER] MODE -> AUTO (ML control)")
            if not auto_mode and self._prev_mode_auto:
                print("[SENDER] MODE -> MANUAL (RC passthrough)")
            self._prev_mode_auto = auto_mode

            fresh    = (time.time() - self._dx_timestamp) <= YAW_TIMEOUT_S
            ml_active = (auto_mode and fresh
                         and not self._tracker_lost
                         and self._base_valid)

            if not auto_mode:
                # ── STATE 1 & 2: MANUAL — pilot flies, RC passthrough ──
                out  = [roll, pilot_pitch, pilot_throttle, pilot_yaw,
                        ch5, ch6, ch7, ch8]
                mode = STATE2_NAME if tracking else STATE1_NAME

            elif ml_active:
                # ── STATE 3: AUTO — ML drives the aircraft (target locked) ──
                #   dx -> yaw   (left/right)
                #   dy -> pitch (up/down)     [changed from throttle]
                #   throttle held at pilot base throttle captured at lock
                final_yaw      = self._dx_to_yaw_pwm(self._dx_latest)
                final_pitch    = self._dy_to_pitch_pwm(self._dy_latest)
                final_throttle = self._base_throttle
                out  = [NEUTRAL_ROLL, final_pitch, final_throttle, final_yaw,
                        ch5, ch6, ch7, ch8]
                mode = STATE3_LOCK_NAME

            else:
                # ── STATE 3 but NO lock yet — neutral hold, wait for target ──
                out  = [NEUTRAL_ROLL, NEUTRAL_PITCH, NEUTRAL_THROTTLE,
                        NEUTRAL_YAW, ch5, ch6, ch7, ch8]
                mode = STATE3_WAIT_NAME

            with self._sent_lock:
                self._last_sent = list(out)
                self._mode      = mode

            # ── Write to FC ──
            if not self.available or self._ser is None or not ENABLE_FC_OUTPUT:
                continue

            data = struct.pack("<8H", *out)
            pkt  = _build_msp(MSP_SET_RAW_RC, data)
            try:
                with self._ser_lock:
                    self._ser.write(pkt)
            except Exception as e:
                if self._verbose:
                    print(f"[SENDER] write error: {e}")

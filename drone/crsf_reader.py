"""
crsf_reader.py — ELRS CRSF receiver (Radxa Q6A, /dev/ttyMSM0)
==============================================================
Reads CRSF RC frames (0x16) from the ELRS receiver and exposes the
latest 16 channel values thread-safely via channels().

Confirmed hardware:
  ELRS Rx -> Radxa Pin 8/10 (GPIO22/23) -> /dev/ttyMSM0 @ 420000
"""

import threading
import time
import serial

from config import CRSF_PORT, CRSF_BAUD

CRSF_SYNC     = 0xC8
CRSF_FRAME_RC = 0x16   # RC channels packed


def _parse_rc(payload) -> list:
    """Decode 22-byte CRSF RC payload -> 16 channels in [1000..2000] us."""
    bits = int.from_bytes(bytes(payload[:22]), "little")
    ch = []
    for i in range(16):
        raw = (bits >> (i * 11)) & 0x7FF
        us = int((raw - 172) / (1811 - 172) * 1000 + 1000)
        ch.append(max(1000, min(2000, us)))
    return ch


class CRSFReader:
    """
    Background CRSF reader.

        crsf = CRSFReader()
        crsf.start()
        ch = crsf.channels()      # 16 values 1000..2000
        crsf.is_connected()       # True if RC frames arriving
    """

    def __init__(self):
        self._lock      = threading.Lock()
        self._ch        = [1500] * 16
        self._ch[2]     = 1000        # throttle starts low
        self._last_rc   = 0.0
        self._running   = False
        self._thread    = None

    def start(self):
        self._running = True
        self._thread  = threading.Thread(
            target=self._loop, daemon=True, name="CRSF")
        self._thread.start()

    def stop(self):
        self._running = False

    def channels(self) -> list:
        with self._lock:
            return list(self._ch)

    def is_connected(self) -> bool:
        # Considered live if an RC frame arrived within the last 0.5 s
        return (time.time() - self._last_rc) < 0.5

    def _loop(self):
        while self._running:
            try:
                s = serial.Serial(CRSF_PORT, CRSF_BAUD, timeout=0.01)
                print(f"[CRSF] Connected: {CRSF_PORT} @ {CRSF_BAUD}")
                buf = bytearray()
                while self._running:
                    d = s.read(64)
                    if d:
                        buf.extend(d)

                    while len(buf) >= 4:
                        if buf[0] != CRSF_SYNC:
                            buf.pop(0)
                            continue
                        length = buf[1]
                        total  = length + 2
                        if len(buf) < total:
                            break
                        if buf[2] == CRSF_FRAME_RC and length >= 24:
                            ch = _parse_rc(buf[3:3 + 22])
                            with self._lock:
                                self._ch = ch
                            self._last_rc = time.time()
                        buf = buf[total:]

                    time.sleep(0.001)
                s.close()
            except Exception as e:
                print(f"[CRSF] Error: {e}  (retry in 1s)")
                time.sleep(1.0)

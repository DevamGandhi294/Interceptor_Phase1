"""
test_combined.py — Verify RC + FC + CH8 mode switch together
=============================================================
Runs the full CommandSender and shows, live:
  - current mode (MANUAL / AUTO-WAIT / AUTO-LOCK) driven by CH8
  - raw RC channels from ELRS
  - the 8 channels being sent to the FC
  - FC telemetry (arm, voltage, attitude)

It feeds a MOCK locked target so you can see AUTO mode take over
when you flip CH8 below 1200.

SAFETY: remove propellers before connecting a battery. In AUTO mode
this WILL command throttle/yaw to the FC.

Run:
  sudo chmod 666 /dev/ttyMSM0 /dev/ttyUSB0
  python3 test_combined.py
"""

import time
import sys

from drone.command_sender import CommandSender


def main():
    print("Starting CommandSender...")
    sender = CommandSender(rate_hz=50, verbose=False)
    time.sleep(1.0)

    # Feed a mock locked target so AUTO mode has something to act on.
    mock_dx, mock_dy, mock_area = 40, -20, 5000

    try:
        while True:
            sender.send_direction("ON TARGET", True, mock_dx, mock_dy, mock_area)

            crsf = sender.get_crsf_channels()
            sent = sender.get_sent_channels()
            mode = sender.get_mode()
            fc   = sender.get_fc_state()

            ch8 = crsf[7] if len(crsf) >= 8 else 0

            sys.stdout.write("\033[H\033[J")
            print("=" * 64)
            print(f"  MODE: {mode:<10}   CH8={ch8}   "
                  f"(<1200=AUTO  >=1200=MANUAL)")
            print("=" * 64)
            print("  RC IN (CH1-8):  " +
                  "  ".join(f"{c}" for c in crsf[:8]))
            print("  TO FC (CH1-8):  " +
                  "  ".join(f"{c}" for c in sent))
            print("-" * 64)
            print(f"  FC: {'ARMED' if fc['armed'] else 'DISARMED':<9} "
                  f"| {fc['voltage']:.1f}V "
                  f"| R:{fc['roll']:+.1f} P:{fc['pitch']:+.1f} Y:{fc['yaw']:+.0f}")
            print(f"  follow_active: {sender.is_follow_active()}")
            print("-" * 64)
            print("  Flip CH8 low (<1200) -> MODE becomes AUTO-LOCK")
            print("  Flip CH8 high        -> MODE becomes MANUAL (passthrough)")
            print("  Ctrl+C to quit.")

            time.sleep(0.1)
    except KeyboardInterrupt:
        print("\nStopping...")
    finally:
        sender.close()


if __name__ == "__main__":
    main()

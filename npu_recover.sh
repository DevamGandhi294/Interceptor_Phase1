#!/bin/bash
# npu_recover.sh — restart the cDSP remoteproc to clear a wedged NPU session
# Run this instead of rebooting when npu_test.py hangs with DspTransport errors.

set -e

echo "== remoteproc state before =="
for r in /sys/class/remoteproc/remoteproc*; do
    [ -e "$r/name" ] || continue
    echo "  $r  name=$(cat "$r/name")  state=$(cat "$r/state")"
done

# find the remoteproc whose name contains 'cdsp'
CDSP=""
for r in /sys/class/remoteproc/remoteproc*; do
    [ -e "$r/name" ] || continue
    if cat "$r/name" | grep -qi cdsp; then
        CDSP="$r"
        break
    fi
done

if [ -z "$CDSP" ]; then
    echo "!! could not find a cdsp remoteproc — reboot instead."
    exit 1
fi

echo "== bouncing $CDSP ($(cat "$CDSP/name")) =="
echo stop  | sudo tee "$CDSP/state" >/dev/null
sleep 1
echo start | sudo tee "$CDSP/state" >/dev/null
sleep 2

echo "== remoteproc state after =="
echo "  $CDSP  state=$(cat "$CDSP/state")"
echo "Done. Re-run: python3 npu_test.py"

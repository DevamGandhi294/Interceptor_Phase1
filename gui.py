"""
gui.py  —  HUD / overlay drawing for the Aim Tracker (Phase 1)
==============================================================
Pure drawing. No detection, no tracking, no camera logic.
main.py builds a `state` dict each frame and calls draw_hud().

HEADLESS AUTO-TRACK build:
  - No manual "SPACE to lock" — tracking auto-seeds on detection.
    The pre-lock detection box is drawn cyan + labelled "DETECTED"
    (it becomes green automatically once NanoTrack locks).
  - Removed all references to tracker.reacquire_remaining, which does
    NOT exist on NanoTracker and crashed draw_hud the moment the
    tracker entered COASTING. COAST now shows the coast/max counter.
"""

import cv2

from config import REACQUIRE_SECONDS
from detection import CLASSES

# ── Colours (BGR) ─────────────────────────────────────────────────────────────
C_LOCK     = (0, 255, 0)
C_COAST    = (0, 165, 255)
C_REACQ    = (0, 0, 255)
C_IDLE     = (0, 255, 255)
C_INFO     = (0, 200, 255)
C_GREY     = (180, 180, 180)
C_DIM      = (150, 150, 150)
C_FC       = (200, 200, 50)
C_TIMELINE_BG     = (40, 40, 40)
C_TIMELINE_FILL   = (0, 200, 255)
C_TIMELINE_HANDLE = (0, 255, 255)
FONT       = cv2.FONT_HERSHEY_SIMPLEX


# ── Small primitives ──────────────────────────────────────────────────────────
def draw_crosshair(frame, cx, cy, size=20, color=C_IDLE, thickness=1):
    cv2.line(frame, (cx - size, cy), (cx + size, cy), color, thickness)
    cv2.line(frame, (cx, cy - size), (cx, cy + size), color, thickness)


def draw_zoom_inset(frame, target_box, inset_size=120, padding=10):
    fh, fw = frame.shape[:2]
    x1, y1, x2, y2 = target_box[:4]
    cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
    bw, bh = max(x2 - x1, 10), max(y2 - y1, 10)
    cx1 = max(0, cx - bw // 2); cy1 = max(0, cy - bh // 2)
    cx2 = min(fw, cx + bw // 2); cy2 = min(fh, cy + bh // 2)
    crop = frame[cy1:cy2, cx1:cx2]
    if crop.shape[0] < 4 or crop.shape[1] < 4:
        return frame
    zoom = cv2.resize(crop, (inset_size, inset_size), interpolation=cv2.INTER_LINEAR)
    zc = inset_size // 2
    cv2.line(zoom, (zc - 10, zc), (zc + 10, zc), C_LOCK, 1)
    cv2.line(zoom, (zc, zc - 10), (zc, zc + 10), C_LOCK, 1)
    ix = fw - inset_size - padding
    frame[padding:padding + inset_size, ix:ix + inset_size] = zoom
    cv2.rectangle(frame, (ix, padding), (ix + inset_size, padding + inset_size),
                  C_DIM, 1)
    return frame


def _draw_dashed_box(frame, box, color=(255, 100, 0), dash=8):
    px1, py1, px2, py2 = box
    for x in range(px1, px2, dash * 2):
        cv2.line(frame, (x, py1), (min(x + dash, px2), py1), color, 1)
        cv2.line(frame, (x, py2), (min(x + dash, px2), py2), color, 1)
    for y in range(py1, py2, dash * 2):
        cv2.line(frame, (px1, y), (px1, min(y + dash, py2)), color, 1)
        cv2.line(frame, (px2, y), (px2, min(y + dash, py2)), color, 1)


# ── FC attitude block ─────────────────────────────────────────────────────────
def _draw_fc_attitude(frame, attitude):
    fh = frame.shape[0]
    if attitude is None:
        cv2.putText(frame, "FC: no telemetry", (10, fh - 78),
                    FONT, 0.5, C_REACQ, 1)
        return
    yaw   = attitude.get('yaw',   0.0)
    pitch = attitude.get('pitch', 0.0)
    roll  = attitude.get('roll',  0.0)
    cv2.putText(frame, f"Yaw  : {yaw:+6.1f}", (10, fh - 78), FONT, 0.55, C_FC, 1)
    cv2.putText(frame, f"Pitch: {pitch:+6.1f}", (10, fh - 60), FONT, 0.55, C_FC, 1)
    cv2.putText(frame, f"Roll : {roll:+6.1f}", (10, fh - 42), FONT, 0.55, C_FC, 1)


# ── Video scrub timeline (file playback only) ─────────────────────────────────
def _fmt_time(seconds):
    seconds = max(0, int(seconds))
    m, s = divmod(seconds, 60)
    h, m = divmod(m, 60)
    return f"{h:02d}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"


def draw_timeline(frame, frame_number=0, total_frames=0, fps=30, visible=True):
    if not visible or total_frames <= 0:
        return frame

    fh, fw = frame.shape[:2]
    TH = 28
    bar_x1, bar_x2 = 70, fw - 70
    strip_y = fh - TH

    ratio = max(0.0, min(1.0, frame_number / max(1, total_frames - 1)))

    cv2.rectangle(frame, (0, strip_y), (fw, fh), (20, 20, 20), -1)

    track_y = strip_y + TH // 2
    cv2.line(frame, (bar_x1, track_y), (bar_x2, track_y), C_TIMELINE_BG, 4)

    fill_x = bar_x1 + int((bar_x2 - bar_x1) * ratio)
    cv2.line(frame, (bar_x1, track_y), (fill_x, track_y), C_TIMELINE_FILL, 4)

    cv2.circle(frame, (fill_x, track_y), 6, C_TIMELINE_HANDLE, -1)
    cv2.circle(frame, (fill_x, track_y), 6, (0, 0, 0), 1)

    cur_s   = frame_number / fps if fps > 0 else 0
    total_s = total_frames / fps if fps > 0 else 0
    cv2.putText(frame, _fmt_time(cur_s), (8, strip_y + TH - 9),
                FONT, 0.45, C_DIM, 1)
    total_txt = _fmt_time(total_s)
    (tw, _), _ = cv2.getTextSize(total_txt, FONT, 0.45, 1)
    cv2.putText(frame, total_txt, (fw - tw - 8, strip_y + TH - 9),
                FONT, 0.45, C_DIM, 1)

    return frame


# ── Main entry point ──────────────────────────────────────────────────────────
def draw_hud(frame, state):
    """
    Draw the full HUD. `state` keys (all optional except aim):
      detections     : list of (x1,y1,x2,y2,conf,cls_id)
      fps            : float
      aim            : (aim_x, aim_y)        REQUIRED
      lock_active    : bool
      predicted_box  : (x1,y1,x2,y2) or None
      matched_box    : (x1,y1,x2,y2,conf,cls_id) or None
      delta          : (dx, dy)
      tracker        : NanoTracker (for lost_frames / reacquiring / MAX_LOST)
      attitude       : {'yaw','pitch','roll'} or None
      source_label   : str
      mode           : str  (CH8 state name shown top-left)
    """
    fh, fw = frame.shape[:2]
    aim_x, aim_y = state['aim']

    detections   = state.get('detections', [])
    fps          = state.get('fps', 0.0)
    lock_active  = state.get('lock_active', False)
    predicted    = state.get('predicted_box')
    matched      = state.get('matched_box')
    delta        = state.get('delta', (0, 0))
    tracker      = state.get('tracker')
    attitude     = state.get('attitude')
    source_label = state.get('source_label', 'webcam')
    mode_label   = state.get('mode', '')

    # All detections (grey)
    for det in detections:
        x1, y1, x2, y2, conf, cls_id = det
        cv2.rectangle(frame, (x1, y1), (x2, y2), C_GREY, 1)
        cv2.putText(frame, f"{CLASSES[cls_id]} {conf:.2f}", (x1, y1 - 4),
                    FONT, 0.4, C_GREY, 1)

    if not lock_active:
        # ── AUTO-TRACK: no manual lock. Show detection as "DETECTED";
        #    it turns green automatically the instant NanoTrack seeds. ──
        if detections:
            nearest = min(detections, key=lambda d:
                          ((d[0] + d[2]) // 2 - aim_x) ** 2 +
                          ((d[1] + d[3]) // 2 - aim_y) ** 2)
            x1, y1, x2, y2 = nearest[:4]
            cv2.rectangle(frame, (x1, y1), (x2, y2), C_IDLE, 2)
            cv2.putText(frame, "DETECTED", (x1, y1 - 8),
                        FONT, 0.5, C_IDLE, 1)
    else:
        reacq = bool(tracker and tracker.reacquiring)
        if reacq:
            color = C_COAST      # coasting = orange, not red RE-ACQ
        elif not matched:
            color = C_COAST
        else:
            color = C_LOCK

        if predicted and not reacq:
            _draw_dashed_box(frame, predicted)

        draw_box = matched or predicted
        if draw_box:
            bx1, by1, bx2, by2 = draw_box[:4]
            cv2.rectangle(frame, (bx1, by1), (bx2, by2), color, 2)
            ocx, ocy = (bx1 + bx2) // 2, (by1 + by2) // 2
            cv2.line(frame, (aim_x, aim_y), (ocx, ocy), color, 1)
            cv2.circle(frame, (ocx, ocy), 5, color, -1)
            if matched:
                cls_id = matched[5] if len(matched) > 5 else 0
                label = f"LOCKED {CLASSES[cls_id]}"
            elif reacq:
                # NanoTracker has no reacquire_remaining — use coast counter
                mx = getattr(tracker, 'MAX_LOST', 1) or 1
                label = f"COAST {getattr(tracker,'lost_frames',0)}/{mx}"
            else:
                mx = getattr(tracker, 'MAX_LOST', 1) or 1
                label = f"COAST {getattr(tracker,'lost_frames',0)}/{mx}"
            cv2.putText(frame, label, (bx1, by1 - 22), FONT, 0.5, color, 1)

        dx, dy = delta
        cv2.putText(frame, f"dX:{dx:+d}px", (10, fh - 24), FONT, 0.65, C_LOCK, 2)
        cv2.putText(frame, f"dY:{dy:+d}px", (10, fh - 4), FONT, 0.65, C_LOCK, 2)

        # Track health bar (coast-based; no reacquire_remaining)
        if tracker:
            mx = getattr(tracker, 'MAX_LOST', 1) or 1
            lost = getattr(tracker, 'lost_frames', 0)
            bw = 150
            filled = max(0, int(bw * (1 - lost / mx)))
            cv2.rectangle(frame, (fw - 160, 10), (fw - 10, 28), (50, 50, 50), -1)
            cv2.rectangle(frame, (fw - 160, 10), (fw - 160 + filled, 28), C_LOCK, -1)

    # Crosshair colour by state
    cross = (C_LOCK if (lock_active and not (tracker and tracker.reacquiring))
             else C_COAST if (lock_active and tracker and tracker.reacquiring)
             else C_IDLE)
    draw_crosshair(frame, aim_x, aim_y, color=cross)

    # FC attitude (bottom-left)
    _draw_fc_attitude(frame, attitude)

    # Top-left info
    cv2.putText(frame, f"FPS: {fps:.1f}", (10, 25), FONT, 0.7, C_INFO, 2)
    cv2.putText(frame, f"Drones: {len(detections)}", (10, 55), FONT, 0.7, C_INFO, 2)

    # CH8 state name (STANDBY / SEARCHING / ENGAGED ...) — colour by state
    if mode_label:
        mc = (0, 255, 0) if "LOCK" in mode_label else \
             (0, 80, 255) if "NO TARGET" in mode_label else \
             (0, 220, 255) if "SEARCH" in mode_label else \
             (180, 180, 180)
        cv2.putText(frame, mode_label, (10, 88), FONT, 0.8, mc, 2)

    cv2.putText(frame, "AUTO-TRACK  |  headless  |  Ctrl-C=quit",
                (10, 112), FONT, 0.4, C_DIM, 1)

    # Source label bottom-right
    txt = f"SRC: {source_label}"
    (tw, _), _ = cv2.getTextSize(txt, FONT, 0.4, 1)
    cv2.putText(frame, txt, (fw - tw - 8, fh - 8), FONT, 0.4, (100, 200, 100), 1)

    return frame

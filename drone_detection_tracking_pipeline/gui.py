"""Minimal visualization helpers for the demo."""

import cv2


def _draw_box(img, box, color, thickness=2):
    if box is None:
        return
    
    x1, y1, x2, y2 = (int(v) for v in box)
    cv2.rectangle(img, (x1, y1), (x2, y2), color, thickness)


def draw_zoom_inset(img, box):
    if box is None:
        return img
    
    return img


def draw_hud(img, data):
    out = img.copy()
    fh, fw = out.shape[:2]
    aim = data.get("aim", (fw // 2, fh // 2))
    detections = data.get("detections", [])
    fps = data.get("fps", 0.0)
    lock_active = data.get("lock_active", False)
    delta = data.get("delta", (0, 0))
    track_xy = data.get("track_xy", None)
    source_label = data.get("source_label", "")

    cv2.circle(out, aim, 4, (80, 80, 80), 1)
    cv2.line(out, (aim[0] - 12, aim[1]), (aim[0] + 12, aim[1]), (80, 80, 80), 1)
    cv2.line(out, (aim[0], aim[1] - 12), (aim[0], aim[1] + 12), (80, 80, 80), 1)

    if track_xy is not None:
        cv2.circle(out, track_xy, 6, (0, 255, 0), 2)
        cv2.line(out, (track_xy[0] - 8, track_xy[1]), (track_xy[0] + 8, track_xy[1]), (0, 255, 0), 2)
        cv2.line(out, (track_xy[0], track_xy[1] - 8), (track_xy[0], track_xy[1] + 8), (0, 255, 0), 2)

    for d in detections:
        x1, y1, x2, y2, score, _ = d
        _draw_box(out, (x1, y1, x2, y2), (0, 200, 255), 1)
        cv2.putText(out, f"{score:.2f}", (x1, max(0, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 200, 255), 1)

    cv2.putText(out, f"{source_label}", (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    cv2.putText(out, f"FPS: {fps:.1f}  dx={delta[0]} dy={delta[1]}", (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

    if track_xy is not None:
        cv2.putText(out, f"Track x={track_xy[0]} y={track_xy[1]}", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
    
    return out


def draw_timeline(img, frame_number, total_frames, fps, visible=True):
    if not visible:
        return img

    out = img.copy()
    fh, fw = out.shape[:2]
    y = fh - 18
    cv2.rectangle(out, (70, y - 8), (fw - 70, y + 8), (40, 40, 40), -1)
        
    if total_frames > 1:
        ratio = frame_number / max(1, total_frames - 1)
        x = int(70 + ratio * (fw - 140))
        cv2.circle(out, (x, y), 6, (0, 255, 255), -1)

    cv2.putText(out, f"frame {frame_number}/{total_frames} @ {fps:.1f}fps", (10, fh - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)

    return out
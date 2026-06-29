"""
nano_reid_test.py  —  NanoTrack + Re-ID  (5 improvements)
==========================================================
Fix 1: Smart template save      — quality filter before saving
Fix 2: Periodic re-seed         — keeps NanoTrack correlation fresh
Fix 3: Adaptive Re-ID threshold — auto-adjusts to your drone + lighting
Fix 4: Velocity-aware search    — handles fast moves
Fix 5: Scale drift detection    — catches drone coming close/far

Selection modes:
  Click           → auto bbox around nearest dark object at click point
  Click + drag    → manual bbox selection
  V               → load video file
  A               → skip back 10 seconds
  D               → skip forward 10 seconds
  R               → reset
  Q               → quit

Box colors:
  GREEN   = tracking + Re-ID confirmed
  YELLOW  = building templates (first N frames)
  PURPLE  = Re-ID says wrong object
  ORANGE  = re-seeding (refreshing template)
  RED     = lost
"""

import cv2
import numpy as np
from collections import deque
import time
import os

# ── config ────────────────────────────────────────────────────────────────────
BACKBONE   = "models/nanotrack_backbone_sim.onnx"
HEAD       = "models/nanotrack_head_sim.onnx"

CAMERA_INDEX = 1
WIDTH        = 640
HEIGHT       = 480

# auto bbox settings
AUTO_BBOX_EXPAND   = 1.4    # expand detected contour bbox by this factor
AUTO_BBOX_MIN_AREA = 10     # min contour area to consider
AUTO_BBOX_MAX_AREA = 80000  # max contour area to consider
AUTO_DARK_THRESH   = 100    # pixel threshold for dark object detection

# Fix 1 — smart template save
TEMPLATE_SAVE_EVERY   = 15
TEMPLATE_BANK_SIZE    = 10
BBOX_STABLE_RATIO     = 0.25
MIN_BBOX_SIZE         = 16

# Fix 2 — periodic re-seed
RESEED_EVERY          = 60

# Fix 3 — adaptive threshold
SIMILARITY_THR_BASE    = 0.55
ADAPTIVE_THR_FACTOR    = 0.85
MIN_TEMPLATES_ADAPTIVE = 5

# Fix 4 — velocity
VEL_HISTORY        = 5
VEL_HIGH_THRESHOLD = 40

# Fix 5 — scale drift
SCALE_DRIFT_RATIO  = 1.8

# Re-ID check
REID_CHECK_EVERY   = 20


# ── Re-ID encoder ─────────────────────────────────────────────────────────────
try:
    import torch
    import torch.nn.functional as F
    import torchreid
    HAVE_REID = True
    print("[ReID] torchreid found — using OSNet-0.25")
except ImportError:
    HAVE_REID = False
    print("[ReID] torchreid not found — using histogram fallback")


class ReIDEncoder:
    def __init__(self):
        if HAVE_REID:
            self.device = torch.device(
                "cuda" if torch.cuda.is_available() else "cpu")
            print(f"[ReID] Loading OSNet-0.25 on {self.device} ...")
            self.model = torchreid.models.build_model(
                name="osnet_x0_25", num_classes=1, pretrained=True)
            self.model.eval().to(self.device)
            self.mean = torch.tensor([0.485,0.456,0.406],
                        device=self.device).view(1,3,1,1)
            self.std  = torch.tensor([0.229,0.224,0.225],
                        device=self.device).view(1,3,1,1)
            print("[ReID] OSNet-0.25 ready")

    def encode(self, frame, box_xyxy):
        x1,y1,x2,y2 = (int(v) for v in box_xyxy)
        fh,fw = frame.shape[:2]
        x1=max(0,x1); y1=max(0,y1)
        x2=min(fw,x2); y2=min(fh,y2)
        if x2-x1 < MIN_BBOX_SIZE or y2-y1 < MIN_BBOX_SIZE:
            return None
        crop = frame[y1:y2, x1:x2]
        try:
            return self._osnet(crop) if HAVE_REID else self._histogram(crop)
        except Exception as e:
            print(f"[ReID] encode error: {e}")
            return None

    def _osnet(self, crop):
        img = cv2.resize(crop, (128, 256))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32)/255.0
        t   = torch.from_numpy(img).permute(2,0,1).unsqueeze(0).to(self.device)
        t   = (t - self.mean) / self.std
        with torch.no_grad():
            feat = self.model(t)
            feat = F.normalize(feat, p=2, dim=1)
        return feat.squeeze(0).cpu().numpy().astype(np.float32)

    def _histogram(self, crop):
        img  = cv2.resize(crop, (64,64))
        hist = [cv2.calcHist([img],[ch],None,[64],[0,256]).flatten()
                for ch in range(3)]
        vec  = np.concatenate(hist).astype(np.float32)
        norm = np.linalg.norm(vec)
        return vec / norm if norm > 0 else vec

    @staticmethod
    def similarity(a, b):
        if a is None or b is None: return 0.0
        a = a / (np.linalg.norm(a) + 1e-8)
        b = b / (np.linalg.norm(b) + 1e-8)
        return float(np.dot(a, b))


# ── template bank ─────────────────────────────────────────────────────────────
class TemplateBank:
    def __init__(self, encoder):
        self._enc       = encoder
        self._vecs      = deque(maxlen=TEMPLATE_BANK_SIZE)
        self.threshold  = SIMILARITY_THR_BASE
        self.last_score = None
        self.last_status= "NO TEMPLATES"

    def try_save(self, frame, box, prev_box):
        x1,y1,x2,y2 = box
        w, h = x2-x1, y2-y1
        fh, fw = frame.shape[:2]
        if x1 < 2 or y1 < 2 or x2 > fw-2 or y2 > fh-2:
            return False
        if w < MIN_BBOX_SIZE or h < MIN_BBOX_SIZE:
            return False
        if prev_box is not None:
            px1,py1,px2,py2 = prev_box
            prev_area = max(1, (px2-px1)*(py2-py1))
            ratio = abs(w*h - prev_area) / prev_area
            if ratio > BBOX_STABLE_RATIO:
                return False
        vec = self._enc.encode(frame, box)
        if vec is None:
            return False
        self._vecs.append(vec)
        self._update_adaptive_threshold()
        print(f"[BANK] saved  count={len(self._vecs)}  thr={self.threshold:.3f}")
        return True

    def _update_adaptive_threshold(self):
        if len(self._vecs) < MIN_TEMPLATES_ADAPTIVE:
            self.threshold = SIMILARITY_THR_BASE
            return
        vecs = list(self._vecs)
        sims = [ReIDEncoder.similarity(vecs[i], vecs[j])
                for i in range(len(vecs))
                for j in range(i+1, len(vecs))]
        if sims:
            mean_sim = float(np.mean(sims))
            self.threshold = max(0.35, mean_sim * ADAPTIVE_THR_FACTOR)

    def verify(self, frame, box):
        if len(self._vecs) == 0:
            self.last_status = "NO TEMPLATES"
            return True, 1.0
        vec = self._enc.encode(frame, box)
        if vec is None:
            self.last_status = "BAD CROP"
            return True, 1.0
        scores  = [ReIDEncoder.similarity(vec, v) for v in self._vecs]
        best    = float(max(scores))
        is_same = best >= self.threshold
        self.last_score  = best
        self.last_status = f"{'SAME' if is_same else 'DIFF'}  {best:.3f}"
        print(f"[REID] best={best:.3f}  thr={self.threshold:.3f}"
              f"  → {'SAME' if is_same else 'DIFFERENT OBJECT'}")
        return is_same, best

    def reset(self):
        self._vecs.clear()
        self.threshold   = SIMILARITY_THR_BASE
        self.last_score  = None
        self.last_status = "NO TEMPLATES"

    @property
    def count(self): return len(self._vecs)


# ── velocity tracker ──────────────────────────────────────────────────────────
class VelocityTracker:
    def __init__(self):
        self._centers = deque(maxlen=VEL_HISTORY)

    def update(self, box):
        self._centers.append(((box[0]+box[2])//2, (box[1]+box[3])//2))

    def velocity(self):
        if len(self._centers) < 2:
            return 0.0, 0.0, 0.0
        dx = self._centers[-1][0] - self._centers[0][0]
        dy = self._centers[-1][1] - self._centers[0][1]
        n  = len(self._centers) - 1
        vx, vy = dx/n, dy/n
        return vx, vy, (vx**2+vy**2)**0.5

    def predicted_center(self):
        if len(self._centers) < 2:
            return None
        vx, vy, _ = self.velocity()
        cx, cy = self._centers[-1]
        return int(cx+vx), int(cy+vy)

    def reset(self):
        self._centers.clear()


# ── NanoTrack ─────────────────────────────────────────────────────────────────
def make_tracker():
    p = cv2.TrackerNano_Params()
    p.backbone = BACKBONE
    p.neckhead = HEAD
    return cv2.TrackerNano_create(p)


def seed_tracker(frame, box_xyxy):
    x1,y1,x2,y2 = (int(v) for v in box_xyxy)
    w,h = x2-x1, y2-y1
    if w <= 0 or h <= 0:
        return None
    trk = make_tracker()
    trk.init(frame, (x1,y1,w,h))
    print(f"[NANO] seeded  ({x1},{y1},{x2},{y2})  {w}x{h}")
    return trk


# ── auto bbox from click point ────────────────────────────────────────────────
def auto_bbox(frame, click_x, click_y):
    """
    Given a click point, find the nearest dark object and return its bbox.
    Uses adaptive threshold + contour finding.
    Returns (x1,y1,x2,y2) or None if nothing found near click.
    """
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    fh, fw = frame.shape[:2]

    # adaptive threshold — finds dark objects against bright sky
    _, mask = cv2.threshold(gray, AUTO_DARK_THRESH, 255, cv2.THRESH_BINARY_INV)

    # also try adaptive threshold for varying backgrounds
    adapt = cv2.adaptiveThreshold(gray, 255,
                                  cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                  cv2.THRESH_BINARY_INV, 31, 8)
    mask = cv2.bitwise_or(mask, adapt)

    # clean noise
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3,3))
    mask   = cv2.morphologyEx(mask, cv2.MORPH_OPEN,  kernel)
    mask   = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    # find contours
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)

    best_box  = None
    best_dist = float("inf")

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < AUTO_BBOX_MIN_AREA or area > AUTO_BBOX_MAX_AREA:
            continue
        x,y,w,h = cv2.boundingRect(cnt)
        cx = x + w//2
        cy = y + h//2
        dist = ((cx-click_x)**2 + (cy-click_y)**2)**0.5
        if dist < best_dist:
            best_dist = dist
            best_box  = (x, y, w, h)

    if best_box is None:
        # fallback — fixed size box around click
        size = 60
        x1 = max(0, click_x - size//2)
        y1 = max(0, click_y - size//2)
        x2 = min(fw, click_x + size//2)
        y2 = min(fh, click_y + size//2)
        print(f"[AUTO] no contour found — using fixed box at click")
        return (x1, y1, x2, y2)

    # expand bbox by factor
    x,y,w,h = best_box
    cx, cy   = x+w//2, y+h//2
    nw = int(w * AUTO_BBOX_EXPAND)
    nh = int(h * AUTO_BBOX_EXPAND)
    x1 = max(0,  cx - nw//2)
    y1 = max(0,  cy - nh//2)
    x2 = min(fw, cx + nw//2)
    y2 = min(fh, cy + nh//2)
    print(f"[AUTO] contour found  dist={best_dist:.0f}px"
          f"  raw={w}x{h}  expanded=({x1},{y1},{x2},{y2})")
    return (x1, y1, x2, y2)


# ── video browser ─────────────────────────────────────────────────────────────
def browse_video():
    try:
        import tkinter as tk
        from tkinter import filedialog
        root = tk.Tk(); root.withdraw()
        path = filedialog.askopenfilename(
            title="Select video",
            filetypes=[("Video files","*.mp4 *.avi *.mov *.mkv *.MP4"),
                       ("All files","*.*")])
        root.destroy()
        return path or None
    except Exception as e:
        print(f"[VIDEO] dialog error: {e} — enter path manually:")
        p = input("Path: ").strip()
        return p if p else None


# ── mouse state ───────────────────────────────────────────────────────────────
drawing     = False
drag_start  = None
drag_end    = None
click_point = None   # single click (no drag)
pending_box = None


def mouse_cb(event, x, y, flags, param):
    global drawing, drag_start, drag_end, click_point, pending_box

    if event == cv2.EVENT_LBUTTONDOWN:
        drawing    = True
        drag_start = (x, y)
        drag_end   = (x, y)
        click_point = None

    elif event == cv2.EVENT_MOUSEMOVE:
        if drawing:
            drag_end = (x, y)

    elif event == cv2.EVENT_LBUTTONUP:
        drawing  = False
        drag_end = (x, y)
        dx = abs(drag_end[0] - drag_start[0])
        dy = abs(drag_end[1] - drag_start[1])

        if dx > 8 and dy > 8:
            # manual drag bbox
            x1 = min(drag_start[0], drag_end[0])
            y1 = min(drag_start[1], drag_end[1])
            x2 = max(drag_start[0], drag_end[0])
            y2 = max(drag_start[1], drag_end[1])
            pending_box = (x1, y1, x2, y2)
            print(f"[MANUAL] bbox ({x1},{y1},{x2},{y2})")
        else:
            # single click → auto bbox
            click_point = (x, y)
            print(f"[CLICK] at ({x},{y}) — auto bbox")


# ── main ──────────────────────────────────────────────────────────────────────
def main():
    global pending_box, click_point

    enc  = ReIDEncoder()
    bank = TemplateBank(enc)
    vel  = VelocityTracker()

    trk           = None
    tracking      = False
    last_box      = None
    prev_box      = None
    reid_ok       = True
    reseeding     = False
    frame_n       = 0
    seed_box_area = None
    is_video      = False
    cap           = None
    source_label  = ""

    def open_camera():
        nonlocal cap, is_video, source_label
        if cap is not None: cap.release()
        cap = cv2.VideoCapture(CAMERA_INDEX)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH,  WIDTH)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, HEIGHT)
        is_video     = False
        source_label = f"CAM {CAMERA_INDEX}"
        print(f"[SRC] Camera {CAMERA_INDEX}")

    def open_video(path):
        nonlocal cap, is_video, source_label, frame_n
        if not path: return
        if cap is not None: cap.release()
        cap = cv2.VideoCapture(path)
        if not cap.isOpened():
            print(f"[VIDEO] Cannot open: {path}")
            open_camera(); return
        is_video     = True
        frame_n      = 0
        source_label = os.path.basename(path)
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps_v = cap.get(cv2.CAP_PROP_FPS)
        print(f"[VIDEO] {source_label}  {total} frames  {fps_v:.1f}fps")

    def reset_tracking():
        nonlocal trk,tracking,last_box,prev_box,reid_ok,reseeding,seed_box_area
        trk=None; tracking=False; last_box=None; prev_box=None
        reid_ok=True; reseeding=False; seed_box_area=None
        bank.reset(); vel.reset()
        print("[RESET]")

    # start with camera
    open_camera()

    WIN = "NanoTrack+ReID  |  click=auto select  drag=manual  V=video  R=reset  Q=quit"
    cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WIN, 800, 600)
    cv2.setMouseCallback(WIN, mouse_cb)

    last_frame = None   # keep last frame for auto bbox generation

    while True:
        ok, frame = cap.read()
        if not ok or frame is None:
            if is_video:
                # end of video — hold last frame
                if last_frame is not None:
                    frame = last_frame.copy()
                    cv2.putText(frame, "END OF VIDEO — press R or V",
                                (10, frame.shape[0]//2),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,60,255), 2)
                    cv2.imshow(WIN, frame)
                    key = cv2.waitKey(30) & 0xFF
                    if key == ord('q'): break
                    elif key == ord('r'):
                        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        frame_n = 0; reset_tracking()
                    elif key == ord('v'):
                        path = browse_video()
                        if path: open_video(path); reset_tracking()
                    continue
            else:
                continue

        last_frame = frame.copy()
        frame_n   += 1
        display    = frame.copy()
        fh, fw     = frame.shape[:2]

        # ── handle click → auto bbox ──────────────────────────────────────────
        if click_point is not None:
            cx, cy = click_point
            click_point = None
            auto_box = auto_bbox(frame, cx, cy)
            if auto_box is not None:
                pending_box = auto_box

        # ── seed on new box ───────────────────────────────────────────────────
        if pending_box is not None:
            reset_tracking()
            trk = seed_tracker(frame, pending_box)
            if trk:
                tracking      = True
                last_box      = pending_box
                seed_box_area = ((pending_box[2]-pending_box[0]) *
                                 (pending_box[3]-pending_box[1]))
                bank.try_save(frame, pending_box, None)
            pending_box = None

        # ── NanoTrack update ──────────────────────────────────────────────────
        if tracking and trk is not None:
            vx, vy, speed = vel.velocity()
            fast_move     = speed > VEL_HIGH_THRESHOLD

            ok_t, rect = trk.update(frame)

            if ok_t:
                x,y,w,h = int(rect[0]),int(rect[1]),int(rect[2]),int(rect[3])
                box = (x, y, x+w, y+h)

                # Fix 4: velocity correction
                if fast_move:
                    pred = vel.predicted_center()
                    if pred is not None:
                        pcx,pcy = pred
                        bcx=(box[0]+box[2])//2; bcy=(box[1]+box[3])//2
                        dist=((pcx-bcx)**2+(pcy-bcy)**2)**0.5
                        if dist > speed*3:
                            hw=(box[2]-box[0])//2; hh=(box[3]-box[1])//2
                            box=(pcx-hw,pcy-hh,pcx+hw,pcy+hh)
                            print(f"[VEL] correction speed={speed:.1f}")

                vel.update(box)

                # Fix 5: scale drift
                curr_area = (box[2]-box[0])*(box[3]-box[1])
                if seed_box_area and seed_box_area > 0:
                    ratio = curr_area/seed_box_area
                    if ratio > SCALE_DRIFT_RATIO or ratio < 1/SCALE_DRIFT_RATIO:
                        print(f"[SCALE] drift ratio={ratio:.2f} — reseeding")
                        trk = seed_tracker(frame, box)
                        seed_box_area = curr_area
                        reseeding = True

                # Fix 1: smart template save
                if frame_n % TEMPLATE_SAVE_EVERY == 0:
                    bank.try_save(frame, box, prev_box)

                # Fix 3: Re-ID verify
                if frame_n % REID_CHECK_EVERY == 0 and bank.count > 0:
                    reid_ok, _ = bank.verify(frame, box)

                # Fix 2: periodic reseed
                if frame_n % RESEED_EVERY == 0 and reid_ok:
                    new_trk = seed_tracker(frame, box)
                    if new_trk:
                        trk = new_trk
                        seed_box_area = curr_area
                        reseeding = True
                        print(f"[NANO] periodic reseed @ frame {frame_n}")
                else:
                    if frame_n % RESEED_EVERY != 0:
                        reseeding = False

                prev_box = last_box
                last_box = box

                # box color
                if reseeding:
                    color = (0, 165, 255);  label = "RE-SEED"
                elif not reid_ok:
                    color = (180, 0, 180);  label = "WRONG OBJECT"
                elif bank.count == 0:
                    color = (0, 220, 255);  label = "BUILDING"
                else:
                    color = (0, 255, 0);    label = "TRACKING"

                x1,y1,x2,y2 = box
                cv2.rectangle(display,(x1,y1),(x2,y2),color,2)
                cx2,cy2 = (x1+x2)//2,(y1+y2)//2
                cv2.circle(display,(cx2,cy2),4,color,-1)
                cv2.line(display,(cx2-15,cy2),(cx2+15,cy2),color,1)
                cv2.line(display,(cx2,cy2-15),(cx2,cy2+15),color,1)
                cv2.putText(display,label,(x1,max(y1-8,12)),
                            cv2.FONT_HERSHEY_SIMPLEX,0.5,color,1)
                cv2.putText(display,f"{w}x{h}",(x1,y2+16),
                            cv2.FONT_HERSHEY_SIMPLEX,0.4,(180,255,0),1)

                # velocity arrow
                if speed > 5:
                    cv2.arrowedLine(display,(cx2,cy2),
                                    (int(cx2+vx*8),int(cy2+vy*8)),
                                    (255,200,0),2,tipLength=0.3)

            else:
                tracking = False; trk = None
                if last_box:
                    x1,y1,x2,y2 = last_box
                    cv2.rectangle(display,(x1,y1),(x2,y2),(0,60,255),2)
                cv2.putText(display,"LOST — click or drag to re-select",
                            (10,fh-20),cv2.FONT_HERSHEY_SIMPLEX,
                            0.5,(0,60,255),1)

        # ── drag preview ──────────────────────────────────────────────────────
        if drawing and drag_start and drag_end:
            dx = abs(drag_end[0]-drag_start[0])
            dy = abs(drag_end[1]-drag_start[1])
            if dx > 8 and dy > 8:
                x1=min(drag_start[0],drag_end[0])
                y1=min(drag_start[1],drag_end[1])
                x2=max(drag_start[0],drag_end[0])
                y2=max(drag_start[1],drag_end[1])
                cv2.rectangle(display,(x1,y1),(x2,y2),(255,200,0),1)
                cv2.putText(display,"manual select",(x1,max(y1-6,12)),
                            cv2.FONT_HERSHEY_SIMPLEX,0.45,(255,200,0),1)
            else:
                # show click target crosshair
                cx,cy = drag_start
                cv2.drawMarker(display,(cx,cy),(0,220,255),
                               cv2.MARKER_CROSS,20,1)
                cv2.putText(display,"auto select",(cx+10,cy-10),
                            cv2.FONT_HERSHEY_SIMPLEX,0.45,(0,220,255),1)

        # idle hint
        if not tracking and not drawing:
            cv2.putText(display,"Click = auto select  |  Drag = manual select",
                        (10,30),cv2.FONT_HERSHEY_SIMPLEX,0.55,(200,200,200),1)

        # HUD
        vx,vy,speed = vel.velocity()
        hud = [
            (f"Frame:  {frame_n}",                                (200,200,200)),
            (f"Src:    {source_label}",                           (180,180,180)),
            (f"T:      {bank.count}/{TEMPLATE_BANK_SIZE}",
                (0,255,180) if bank.count>0 else (120,120,120)),
            (f"ReID:   {bank.last_status}",
                (0,255,0) if reid_ok else (180,0,180)),
            (f"Thr:    {bank.threshold:.3f}"
             f"  {'adp' if bank.count>=MIN_TEMPLATES_ADAPTIVE else 'fix'}",
                (0,220,255)),
            (f"Speed:  {speed:.1f}px/f"
             f"  {'FAST' if speed>VEL_HIGH_THRESHOLD else 'ok'}",
                (255,200,0) if speed>VEL_HIGH_THRESHOLD else (200,200,200)),
        ]
        for i,(txt,col) in enumerate(hud):
            cv2.putText(display,txt,(fw-200,20+i*18),
                        cv2.FONT_HERSHEY_SIMPLEX,0.38,col,1)

        cv2.imshow(WIN, display)
        key = cv2.waitKey(1 if not is_video else 25) & 0xFF

        if key == ord('q'):
            break
        elif key == ord('a') or key == ord('d'):
            if cap is not None and is_video:
                total_f = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                if total_f > 0:
                    fps_v = cap.get(cv2.CAP_PROP_FPS) or 30.0
                    skip_f = int(fps_v * 10)
                    if key == ord('d'):
                        new_f = min(total_f - 1, max(0, frame_n + skip_f))
                        print(f"[SKIP] +10s → frame {new_f}")
                    else:
                        new_f = max(0, frame_n - skip_f)
                        print(f"[SKIP] -10s → frame {new_f}")
                    cap.set(cv2.CAP_PROP_POS_FRAMES, new_f)
                    frame_n = new_f
        elif key == ord('r'):
            reset_tracking()
            if is_video:
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                frame_n = 0
        elif key == ord('v'):
            path = browse_video()
            if path:
                open_video(path)
                reset_tracking()
            else:
                open_camera()
                reset_tracking()
        elif key == ord('c'):
            open_camera(); reset_tracking()

    cap.release()
    cv2.destroyAllWindows()
    print("[EXIT]")


if __name__ == "__main__":
    main()
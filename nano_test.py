"""
nano_reid_test.py  —  NanoTrack + Re-ID  (5 improvements)
==========================================================
Fix 1: Smart template save      — quality filter before saving
Fix 2: Periodic re-seed         — keeps NanoTrack correlation fresh
Fix 3: Adaptive Re-ID threshold — auto-adjusts to your drone + lighting
Fix 4: Velocity-aware search    — handles fast moves
Fix 5: Scale drift detection    — catches drone coming close/far

Controls:
  Click+drag  → select object → start tracking
  R           → reset
  Q           → quit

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

# ── config ────────────────────────────────────────────────────────────────────
BACKBONE   = "models/nanotrack_backbone_sim.onnx"
HEAD       = "models/nanotrack_head_sim.onnx"

CAMERA_INDEX = 0
WIDTH        = 640
HEIGHT       = 480

# Fix 1 — smart template save
TEMPLATE_SAVE_EVERY   = 15     # check every N frames (save only if quality ok)
TEMPLATE_BANK_SIZE    = 10     # max stored vectors
BBOX_STABLE_RATIO     = 0.25   # max bbox size change ratio to be "stable"
MIN_BBOX_SIZE         = 16     # minimum bbox side to consider valid crop

# Fix 2 — periodic re-seed
RESEED_EVERY          = 60     # re-init NanoTrack every N frames if Re-ID ok

# Fix 3 — adaptive threshold
SIMILARITY_THR_BASE   = 0.55   # starting threshold
ADAPTIVE_THR_FACTOR   = 0.85   # dynamic_thr = mean_internal_sim * this factor
MIN_TEMPLATES_ADAPTIVE = 5     # need at least this many templates to go adaptive

# Fix 4 — velocity-aware search
VEL_HISTORY           = 5      # frames to average velocity over
VEL_HIGH_THRESHOLD    = 40     # px/frame = "fast move"

# Fix 5 — scale drift
SCALE_DRIFT_RATIO     = 1.8    # if bbox area changes by this ratio → drift

# Re-ID check interval
REID_CHECK_EVERY      = 20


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


# ── template bank with adaptive threshold ─────────────────────────────────────
class TemplateBank:
    def __init__(self, encoder):
        self._enc       = encoder
        self._vecs      = deque(maxlen=TEMPLATE_BANK_SIZE)
        self.threshold  = SIMILARITY_THR_BASE   # starts fixed, goes adaptive
        self.last_score = None
        self.last_status= "NO TEMPLATES"

    # Fix 1 — quality filter before saving
    def try_save(self, frame, box, prev_box):
        """Save template only if crop quality is good."""
        x1,y1,x2,y2 = box
        w, h = x2-x1, y2-y1

        # check 1: bbox fully inside frame
        fh, fw = frame.shape[:2]
        if x1 < 2 or y1 < 2 or x2 > fw-2 or y2 > fh-2:
            print("[BANK] skip save — bbox clipped by frame edge")
            return False

        # check 2: bbox big enough
        if w < MIN_BBOX_SIZE or h < MIN_BBOX_SIZE:
            print("[BANK] skip save — bbox too small")
            return False

        # check 3: bbox stable (not changing size rapidly = not blurry)
        if prev_box is not None:
            px1,py1,px2,py2 = prev_box
            prev_area = max(1, (px2-px1)*(py2-py1))
            curr_area = w * h
            ratio = abs(curr_area - prev_area) / prev_area
            if ratio > BBOX_STABLE_RATIO:
                print(f"[BANK] skip save — bbox unstable (size change {ratio:.2f})")
                return False

        vec = self._enc.encode(frame, box)
        if vec is None:
            return False

        self._vecs.append(vec)

        # Fix 3 — update adaptive threshold after saving
        self._update_adaptive_threshold()
        print(f"[BANK] template saved  count={len(self._vecs)}"
              f"  thr={self.threshold:.3f}")
        return True

    # Fix 3 — compute adaptive threshold from internal similarities
    def _update_adaptive_threshold(self):
        if len(self._vecs) < MIN_TEMPLATES_ADAPTIVE:
            self.threshold = SIMILARITY_THR_BASE
            return
        # compute mean pairwise similarity between stored vectors
        vecs = list(self._vecs)
        sims = []
        for i in range(len(vecs)):
            for j in range(i+1, len(vecs)):
                sims.append(ReIDEncoder.similarity(vecs[i], vecs[j]))
        if sims:
            mean_sim = float(np.mean(sims))
            self.threshold = max(0.35, mean_sim * ADAPTIVE_THR_FACTOR)
            print(f"[BANK] adaptive threshold updated: {self.threshold:.3f}"
                  f"  (mean internal sim={mean_sim:.3f})")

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
        self.threshold  = SIMILARITY_THR_BASE
        self.last_score = None
        self.last_status= "NO TEMPLATES"
        print("[BANK] reset")

    @property
    def count(self): return len(self._vecs)


# ── velocity tracker (Fix 4) ──────────────────────────────────────────────────
class VelocityTracker:
    def __init__(self):
        self._centers = deque(maxlen=VEL_HISTORY)

    def update(self, box):
        cx = (box[0]+box[2])//2
        cy = (box[1]+box[3])//2
        self._centers.append((cx, cy))

    def velocity(self):
        """Returns (vx, vy, speed) in px/frame"""
        if len(self._centers) < 2:
            return 0.0, 0.0, 0.0
        dx = self._centers[-1][0] - self._centers[0][0]
        dy = self._centers[-1][1] - self._centers[0][1]
        n  = len(self._centers) - 1
        vx, vy = dx/n, dy/n
        return vx, vy, (vx**2 + vy**2)**0.5

    def predicted_center(self):
        """Where the drone will be next frame based on velocity"""
        if len(self._centers) < 2:
            return None
        vx, vy, _ = self.velocity()
        cx, cy = self._centers[-1]
        return int(cx + vx), int(cy + vy)

    def reset(self):
        self._centers.clear()


# ── NanoTrack wrapper ─────────────────────────────────────────────────────────
def make_tracker():
    p = cv2.TrackerNano_Params()
    p.backbone = BACKBONE
    p.neckhead = HEAD
    return cv2.TrackerNano_create(p)


def seed_tracker(frame, box_xyxy):
    """Create and seed a new NanoTrack instance. Returns tracker or None."""
    x1,y1,x2,y2 = (int(v) for v in box_xyxy)
    w,h = x2-x1, y2-y1
    if w <= 0 or h <= 0:
        return None
    trk = make_tracker()
    trk.init(frame, (x1,y1,w,h))   # returns None — normal
    print(f"[NANO] seeded  box=({x1},{y1},{x2},{y2})  size=({w}x{h})")
    return trk


# ── mouse ─────────────────────────────────────────────────────────────────────
drawing     = False
drag_start  = None
drag_end    = None
pending_box = None

def mouse_cb(event, x, y, flags, param):
    global drawing, drag_start, drag_end, pending_box
    if event == cv2.EVENT_LBUTTONDOWN:
        drawing=True; drag_start=(x,y); drag_end=(x,y)
    elif event == cv2.EVENT_MOUSEMOVE:
        if drawing: drag_end=(x,y)
    elif event == cv2.EVENT_LBUTTONUP:
        drawing=False; drag_end=(x,y)
        x1=min(drag_start[0],drag_end[0]); y1=min(drag_start[1],drag_end[1])
        x2=max(drag_start[0],drag_end[0]); y2=max(drag_start[1],drag_end[1])
        if x2-x1>8 and y2-y1>8:
            pending_box=(x1,y1,x2,y2)
            print(f"[NANO] selected ({x1},{y1},{x2},{y2})")
        else:
            print("[NANO] box too small")


# ── main ─────────────────────────────────────────────────────────────────────
def main():
    global pending_box

    enc  = ReIDEncoder()
    bank = TemplateBank(enc)
    vel  = VelocityTracker()

    trk          = None
    tracking     = False
    last_box     = None
    prev_box     = None
    reid_ok      = True
    reseeding    = False
    frame_n      = 0
    seed_box_area= None   # Fix 5: area at seed time

    cap = cv2.VideoCapture(CAMERA_INDEX)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, HEIGHT)
    if not cap.isOpened():
        print(f"[ERROR] Cannot open camera {CAMERA_INDEX}"); return

    WIN = "NanoTrack+ReID  |  drag=select  R=reset  Q=quit"
    cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WIN, WIDTH, HEIGHT)
    cv2.setMouseCallback(WIN, mouse_cb)

    print(f"\nFix1: smart save  Fix2: reseed/{RESEED_EVERY}fr"
          f"  Fix3: adaptive thr  Fix4: velocity  Fix5: scale\n")

    while True:
        ok, frame = cap.read()
        if not ok or frame is None: continue

        frame_n += 1
        display  = frame.copy()
        fh, fw   = frame.shape[:2]

        # ── new selection ─────────────────────────────────────────────────────
        if pending_box is not None:
            trk = seed_tracker(frame, pending_box)
            if trk:
                tracking      = True
                last_box      = pending_box
                prev_box      = None
                reid_ok       = True
                reseeding     = False
                seed_box_area = ((pending_box[2]-pending_box[0]) *
                                 (pending_box[3]-pending_box[1]))
                bank.reset()
                vel.reset()
                bank.try_save(frame, pending_box, None)
            pending_box = None

        # ── NanoTrack update ──────────────────────────────────────────────────
        if tracking and trk is not None:
            # Fix 4: predict center from velocity, note for debug
            vx, vy, speed = vel.velocity()
            fast_move = speed > VEL_HIGH_THRESHOLD

            ok_t, rect = trk.update(frame)

            if ok_t:
                x,y,w,h = int(rect[0]),int(rect[1]),int(rect[2]),int(rect[3])
                box = (x, y, x+w, y+h)

                # Fix 4: if fast move and result looks wrong, use velocity prediction
                if fast_move:
                    pred = vel.predicted_center()
                    if pred is not None:
                        pcx, pcy = pred
                        bcx = (box[0]+box[2])//2
                        bcy = (box[1]+box[3])//2
                        dist = ((pcx-bcx)**2 + (pcy-bcy)**2)**0.5
                        if dist > speed * 3:
                            # NanoTrack result is far from predicted — trust velocity
                            hw = (box[2]-box[0])//2
                            hh = (box[3]-box[1])//2
                            box = (pcx-hw, pcy-hh, pcx+hw, pcy+hh)
                            print(f"[VEL] fast move correction applied  speed={speed:.1f}")

                vel.update(box)

                # Fix 5: scale drift detection
                curr_area = (box[2]-box[0]) * (box[3]-box[1])
                if seed_box_area and seed_box_area > 0:
                    scale_ratio = curr_area / seed_box_area
                    if scale_ratio > SCALE_DRIFT_RATIO or \
                       scale_ratio < 1/SCALE_DRIFT_RATIO:
                        print(f"[SCALE] drift detected  ratio={scale_ratio:.2f}"
                              f" — re-seeding NanoTrack")
                        trk = seed_tracker(frame, box)
                        seed_box_area = curr_area
                        reseeding = True

                # Fix 1: smart template save
                if frame_n % TEMPLATE_SAVE_EVERY == 0:
                    bank.try_save(frame, box, prev_box)

                # Re-ID verify
                if frame_n % REID_CHECK_EVERY == 0 and bank.count > 0:
                    reid_ok, _ = bank.verify(frame, box)

                # Fix 2: periodic re-seed (keeps NanoTrack correlation fresh)
                if frame_n % RESEED_EVERY == 0 and reid_ok:
                    print(f"[NANO] periodic re-seed @ frame {frame_n}"
                          f"  Re-ID confirmed")
                    new_trk = seed_tracker(frame, box)
                    if new_trk:
                        trk = new_trk
                        seed_box_area = curr_area
                        reseeding = True
                else:
                    reseeding = False

                prev_box = last_box
                last_box = box

                # ── box color ─────────────────────────────────────────────────
                if reseeding:
                    color = (0, 165, 255)   # ORANGE — re-seeding
                    label = "RE-SEED"
                elif not reid_ok:
                    color = (180, 0, 180)   # PURPLE — wrong object
                    label = "WRONG OBJECT"
                elif bank.count == 0:
                    color = (0, 220, 255)   # YELLOW — building templates
                    label = "BUILDING"
                else:
                    color = (0, 255, 0)     # GREEN — confirmed
                    label = "TRACKING"

                x1,y1,x2,y2 = box
                cv2.rectangle(display,(x1,y1),(x2,y2), color, 2)
                cx,cy = (x1+x2)//2,(y1+y2)//2
                cv2.circle(display,(cx,cy),4,color,-1)
                cv2.line(display,(cx-15,cy),(cx+15,cy),color,1)
                cv2.line(display,(cx,cy-15),(cx,cy+15),color,1)
                cv2.putText(display, label,(x1,max(y1-8,12)),
                            cv2.FONT_HERSHEY_SIMPLEX,0.5,color,1)
                cv2.putText(display,f"{w}x{h}",(x1,y2+16),
                            cv2.FONT_HERSHEY_SIMPLEX,0.4,(180,255,0),1)

                # Fix 4: velocity arrow
                if speed > 5:
                    ex = int(cx + vx*8)
                    ey = int(cy + vy*8)
                    cv2.arrowedLine(display,(cx,cy),(ex,ey),
                                    (255,200,0),2,tipLength=0.3)

            else:
                # NanoTrack lost
                tracking = False; trk = None
                if last_box:
                    x1,y1,x2,y2 = last_box
                    cv2.rectangle(display,(x1,y1),(x2,y2),(0,60,255),2)
                cv2.putText(display,"LOST — drag to re-select",
                            (10,fh-20),cv2.FONT_HERSHEY_SIMPLEX,
                            0.55,(0,60,255),1)

        # ── drag rect ─────────────────────────────────────────────────────────
        if drawing and drag_start and drag_end:
            x1=min(drag_start[0],drag_end[0])
            y1=min(drag_start[1],drag_end[1])
            x2=max(drag_start[0],drag_end[0])
            y2=max(drag_start[1],drag_end[1])
            cv2.rectangle(display,(x1,y1),(x2,y2),(255,200,0),1)
            cv2.putText(display,"selecting...",(x1,max(y1-6,12)),
                        cv2.FONT_HERSHEY_SIMPLEX,0.45,(255,200,0),1)

        if not tracking and not drawing:
            cv2.putText(display,"Click and drag to select object",
                        (10,30),cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,(200,200,200),1)

        # ── HUD ───────────────────────────────────────────────────────────────
        vx,vy,speed = vel.velocity()
        hud_lines = [
            (f"Frame:      {frame_n}",           (200,200,200)),
            (f"Templates:  {bank.count}/{TEMPLATE_BANK_SIZE}",
                (0,255,180) if bank.count>0 else (120,120,120)),
            (f"ReID:       {bank.last_status}",
                (0,255,0) if reid_ok else (180,0,180)),
            (f"Threshold:  {bank.threshold:.3f}  "
             f"{'adaptive' if bank.count>=MIN_TEMPLATES_ADAPTIVE else 'fixed'}",
                (0,220,255)),
            (f"Speed:      {speed:.1f}px/f  "
             f"{'FAST' if speed>VEL_HIGH_THRESHOLD else 'normal'}",
                (255,200,0) if speed>VEL_HIGH_THRESHOLD else (200,200,200)),
            (f"Vel:        {vx:+.1f},{vy:+.1f}",  (200,200,200)),
            (f"Reseed /N:  {RESEED_EVERY}",         (200,200,200)),
        ]
        for i,(txt,col) in enumerate(hud_lines):
            cv2.putText(display, txt, (fw-230, 20+i*18),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, col, 1)

        cv2.imshow(WIN, display)
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'): break
        elif key == ord('r'):
            trk=None; tracking=False; last_box=None
            prev_box=None; reid_ok=True; reseeding=False
            bank.reset(); vel.reset()
            seed_box_area=None
            print("[RESET]")

    cap.release()
    cv2.destroyAllWindows()
    print("[EXIT]")


if __name__ == "__main__":
    main()
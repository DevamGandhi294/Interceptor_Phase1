"""
test_onnx_real.py  —  test best1.onnx on a REAL camera frame (laptop)
=====================================================================
The (1,300,6) NMS format = [x1,y1,x2,y2,score,class] per detection.
With random input, scores are 0 (nothing detected) — that's normal.
This uses the real webcam so we see if scores are real on actual drones.
"""
import onnxruntime as ort, numpy as np, cv2, time

sess = ort.InferenceSession("best1.onnx", providers=["CPUExecutionProvider"])
name = sess.get_inputs()[0].name

cap = cv2.VideoCapture(0)   # laptop webcam; point at a drone / drone photo
time.sleep(0.5)
for _ in range(20):
    ok, frame = cap.read()
    if not ok: continue
    img = cv2.resize(frame, (640,640))
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32)/255.0
    t = np.expand_dims(np.transpose(rgb,(2,0,1)),0)
    out = np.squeeze(sess.run(None,{name:t})[0])   # (300,6)
    scores = out[:,4]
    n = int((scores > 0.1).sum())
    print(f"detections>0.1: {n}   score max: {float(scores.max()):.3f}")
    time.sleep(0.1)
cap.release()
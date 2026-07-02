# Drone Detection and Tracking Pipeline

This project keeps only the vision part of the original setup:

- camera/video source handling
- YOLO drone detection
- NanoTrack single-object tracking
- Re-ID template memory
- B&W blob verification

It does not include flight control, FC output, or logging.

## What it does

1. Opens a camera or video file.
2. Runs YOLO to find the drone.
3. Seeds NanoTrack once a target is locked.
4. Uses NanoTrack for per-frame tracking.
5. Periodically verifies the target with YOLO ROI checks.
6. Falls back to the B&W mask verifier or a full YOLO scan when tracking becomes uncertain.

## Files

- `main.py` is the runtime entry point.
- `camera.py` handles camera and video-file input.
- `detection.py` loads and runs the YOLO model.
- `tracking/nanotrack.py` runs NanoTrack.
- `tracking/reid.py` builds appearance embeddings.
- `tracking/template_bank.py` stores and checks Re-ID templates.
- `tracking/bw_mask.py` performs the dark-blob verification step.

## Run

```bash
python main.py
```

To use a video file:

```bash
python main.py --source /path/to/video.mp4
```

To use a specific camera index:

```bash
python main.py --source 0
```

Keyboard shortcuts:

- `r` reset pipeline
- `v` choose video file
- `c` reopen camera
- `q` quit

## Models

All active model files live inside the project-local `models/` folder:

- `models/phase1.onnx`
- `models/best1_qnn.onnx`
- `models/nanotrack_backbone_sim.onnx`
- `models/nanotrack_head_sim.onnx`

If you move the project elsewhere, keep the `models/` folder with it or adjust `config.py`.

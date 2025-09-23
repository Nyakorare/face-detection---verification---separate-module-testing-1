# YOLO Face Detection (Metrics) and MediaPipe Verification (Live)

This document explains the updated detection and verification stages: YOLOv8 for detection on upload and metrics, and MediaPipe for live verification, with a correlation-based matcher.

## Overview

- Purpose: Verify if the live camera face matches the enrolled template; benchmark detection with YOLO on the metrics page.
- Detection (upload): Ultralytics YOLOv8 face model (`yolov8n-face.pt`).
- Detection (metrics): Ultralytics YOLOv8 face model (`yolov8n-face.pt`).
- Matching: Correlation-based similarity between enrolled face features and live face features.

## YOLO Face Basics

Ultralytics YOLOv8 provides modern, learned object detectors. For faces, a face-specialized checkpoint (e.g., `yolov8n-face.pt`) is used.

- Input: RGB image array.
- Output: One or more bounding boxes with confidence scores; we keep the best face.
- Thresholds: We run with `conf≈0.25` and choose the highest-confidence box.

Parameters used in this app (metrics path):
- `imgsz=640`: Inference size.
- `conf=0.25`: Confidence threshold.
- Selection: Keep the highest-confidence face and convert to `[x1, y1, x2, y2]`.

## Live Verification Flow (MediaPipe)

Live verification uses MediaPipe for detection:

1. Capture RGB frame from the camera.
2. Detect with MediaPipe FaceDetection (model_selection=1, min_detection_confidence≈0.6).
3. Choose the best detection by confidence (tie-break on area) and enforce full-face quality checks.
4. Extract a simple but stable template from the face ROI for comparison.

## Feature Extraction and Matching

After detection, we extract a correlation-friendly template compatible with enrollment:

1. Crop face ROI by bbox.
2. Resize to 100×100.
3. Convert to grayscale and histogram equalization.
4. Flatten to a 10,000‑D vector.
5. Normalize both vectors (divide by L2 norm).
6. Compute correlation coefficient `corr = corrcoef(v1, v2)[0,1]`.
7. Map to [0,1] similarity: `similarity = (corr + 1) / 2`.
8. Threshold (default 0.75) to decide match.

Notes:
- Correlation is robust to global brightness/contrast changes due to equalization and normalization.
- This is not a learned embedding; for production-grade identity verification, consider deep embeddings (FaceNet, ArcFace) with proper liveness.

## Guide Overlay and Verification Gating

The client draws a centered circular guide over the video. We only attempt verification if the detected bbox center and size fall within the guide, improving stability and user experience.

- If outside, we draw a prompt to align the face and keep scanning.
- During scanning, a horizontal animated line and a live progress ratio are displayed.

## Performance

- YOLOv8 is heavier than MediaPipe; we use it for uploads/metrics. MediaPipe keeps the live path responsive.

## Limitations

- No anti‑spoofing. Add liveness checks for higher security requirements.
- Learned detectors (YOLO) can still miss extreme poses/occlusions; quality gating helps consistency.
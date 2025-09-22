# MediaPipe Face Detection (Enrollment)

This document explains how enrollment face detection works in the app, using Google MediaPipe Face Detection.

## Overview

- Purpose: Robust, fast detection for template enrollment.
- Output: One best face per frame with a confidence score, absolute pixel bounding box [x1, y1, x2, y2], and a set of facial keypoints when available (eyes, nose tip, mouth, ears).
- Why MediaPipe: Lightweight, CPU-friendly, well-tuned for common webcams, and exposes stable relative boxes/keypoints.

## Pipeline in this App

1. Input: RGB frame (from upload or live enrollment camera).
2. Detection: `mediapipe.solutions.face_detection.FaceDetection` with:
   - `model_selection=1`: robust for varied distances
   - `min_detection_confidence ≈ 0.6`
3. Box & Keypoints:
   - Convert relative box/keypoints to absolute pixel coordinates (image width/height).
   - Keep the best detection by highest confidence; tie-breaker: largest area.
4. Full-face checks (enrollment quality):
   - Area ratio: face area ≥ ~6% of image.
   - Border padding: face box not touching borders (≥ 2% padding of width/height).
   - If failed, detection is rejected → not enrolled.
5. Template extraction:
   - Crop face ROI, resize to 100×100
   - Convert to grayscale and apply histogram equalization
   - Flatten to a 10,000‑D feature vector
6. Storage: The resulting vector becomes the enrolled template for later verification.

## Keypoints and Wireframe

- Relative keypoints are returned by MediaPipe (typical set: right eye, left eye, nose tip, mouth center, right ear, left ear).
- We draw keypoints and a simple wireframe overlay on the client for UX.
- While keypoints are not strictly required for the correlation template, they are valuable for alignment feedback and guide overlays.

## Performance & Accuracy

- Latency: typically a few milliseconds per frame on CPU.
- Robustness: Works across lighting/distance but is not a face recognition model; it detects faces only.
- Enrollment quality matters more than quantity — good lighting, centered face within the guide circle, and full‑face visibility produce stable templates.

## Limitations

- Not designed for anti‑spoofing (presentation attack detection); consider adding liveness checks (blink, head pose, depth/IR) if needed.
- Glasses/masks can reduce keypoint stability and template quality.

## References

- MediaPipe Face Detection: https://developers.google.com/mediapipe/solutions/vision/face_detection
- Keypoints schema (relative landmarks) described in the above documentation.
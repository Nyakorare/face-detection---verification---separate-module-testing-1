# Detection and Verification Design

## Overview

- Upload image: MediaPipe FaceDetection selects the best single face to enroll.
- Live camera: OpenCV Haar Cascade detects face; we extract simple features and compare to the enrolled face via correlation.

## MediaPipe Face Detection (Upload)

- Library: `mediapipe.solutions.face_detection`
- Config:
  - `model_selection=1` (suitable for faces at a range of distances)
  - `min_detection_confidence≈0.6`
- Output:
  - One face: `face_0` with keys:
    - `score` ∈ [0,1]
    - `facial_area` = [x1, y1, x2, y2]
- Selection:
  - Among detections, pick the highest score; break ties by largest area.
- Enrollment:
  - Crop using `facial_area`, resize to 100×100, convert to grayscale, equalize histogram; flatten to a 10,000-d feature vector.

## Haar Cascade + Correlation (Live Verification)

- Library: OpenCV Haar Cascade `haarcascade_frontalface_default.xml`
- Detection params (tuned to reduce false positives):
  - `scaleFactor=1.1`
  - `minNeighbors=5`
  - `minSize=(50, 50)`
- From the best-detected face, extract features identically to enrollment.

## Comparison

- Normalize both vectors: v / ||v||
- Similarity: `similarity = (corrcoef(v1, v2)[0,1] + 1) / 2` ∈ [0,1]
- Match threshold: default 0.75
- Endpoint returns:
  - `match` (bool), `confidence` (float), `distance` (1 - confidence), `bbox` for live face

## UI Behavior

- Upload: shows summary and expandable details; displays cropped faces.
- Live: overlays a bounding box on video; shows capture frame and cropped face in details.
- Auto session: samples frames for ~5 seconds, aggregates results, and displays final verdict.

## Full-Face Requirement (Upload)

In addition to MediaPipe score, we require a full-face bounding box:

- Coverage: face area must cover at least ~6% of the image (`area_ratio ≥ 0.06`).
- Completeness: bounding box must not be too close to image borders (padding ≥ 2% of width/height).
- If these conditions fail, the server returns an error: "Face not fully visible; please upload a full-face image." 

This improves enrollment quality and verification reliability.



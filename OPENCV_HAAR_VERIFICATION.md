# OpenCV Haar Cascade Verification (Live)

This document explains the verification stage using OpenCV’s Haar Cascade for face detection and a correlation-based matcher.

## Overview

- Purpose: Verify if the live camera face matches the enrolled template.
- Detection: OpenCV’s `haarcascade_frontalface_default.xml` on each captured frame.
- Matching: Correlation-based similarity between enrolled face features and live face features.

## Haar Cascade Basics

Haar Cascades are classical object detectors trained via AdaBoost over Haar-like features.

- Integral Image: Speeds up box feature sums (constant time).
- Haar Features: Edge/line patterns (difference of sums between adjacent rectangles).
- AdaBoost: Combines weak classifiers into strong cascaded stages.
- Cascade: Early rejections on easy negatives; later stages refine detection.

Parameters used in this app:
- `scaleFactor=1.1`: Pyramid scaling between subsequent sizes.
- `minNeighbors=5`: Detection quality threshold; higher = fewer false positives.
- `minSize=(50, 50)`: Ignore very small faces.

We select the best face by a custom confidence proxy (size, aspect ratio, center proximity) and filter below-threshold detections.

## Feature Extraction and Matching

After detection, we extract a simple but stable template compatible with enrollment:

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

- CPU-friendly; Haar + simple features work in real time on most machines.
- Slower session by design (≈12s, ~1 sample/s) to get multiple stable samples and aggregate (>70% matches to pass).

## Limitations

- Haar may struggle with extreme poses or occlusions; guide overlay helps consistency.
- No anti‑spoofing. Add liveness checks for higher security requirements.

## References

- OpenCV Object Detection using Haar Cascades: https://docs.opencv.org/4.x/db/d28/tutorial_cascade_classifier.html
- Viola–Jones paper (2001): Rapid Object Detection using a Boosted Cascade of Simple Features.

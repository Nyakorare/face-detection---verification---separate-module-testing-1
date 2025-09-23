import time
from typing import Dict, Any

import numpy as np

# Reuse detectors from app.py without circular import at module import time
# We will import inside functions.


def _compute_bbox_metrics(image: np.ndarray, bbox_xyxy):
    try:
        x1, y1, x2, y2 = bbox_xyxy
        h, w = image.shape[0], image.shape[1]
        bw = max(0, int(x2) - int(x1))
        bh = max(0, int(y2) - int(y1))
        area_px = bw * bh
        area_ratio = (area_px / float(max(1, w * h))) if w and h else 0.0
        cx_img, cy_img = w / 2.0, h / 2.0
        cx = x1 + bw / 2.0
        cy = y1 + bh / 2.0
        dist_center = float(np.hypot(cx - cx_img, cy - cy_img))
        max_dist = float(np.hypot(cx_img, cy_img))
        dist_center_norm = (dist_center / max_dist) if max_dist > 0 else 0.0
        aspect_ratio = (bw / float(bh)) if bh > 0 else 0.0
        return {
            'bbox': [int(x1), int(y1), int(x2), int(y2)],
            'width': int(bw),
            'height': int(bh),
            'area_px': int(area_px),
            'area_ratio': float(area_ratio),
            'center_distance_norm': float(dist_center_norm),
            'aspect_ratio': float(aspect_ratio)
        }
    except Exception:
        return {
            'bbox': None,
            'width': 0,
            'height': 0,
            'area_px': 0,
            'area_ratio': 0.0,
            'center_distance_norm': 0.0,
            'aspect_ratio': 0.0
        }


def analyze_image_with_both_algorithms(image: np.ndarray) -> Dict[str, Any]:
    """Run both MediaPipe and OpenCV Haar detectors and return comparable metrics."""
    from app import detect_faces_mediapipe, detect_faces_opencv

    results: Dict[str, Any] = {}

    # MediaPipe analysis
    t0 = time.perf_counter()
    mp_faces = detect_faces_mediapipe(image)
    mp_time_ms = (time.perf_counter() - t0) * 1000.0
    if mp_faces:
        first = list(mp_faces.values())[0]
        bbox = first.get('facial_area')
        score = float(first.get('score', 0.0))
        metrics = _compute_bbox_metrics(image, bbox)
        results['mediapipe'] = {
            'found': True,
            'time_ms': float(mp_time_ms),
            'score': score,
            **metrics
        }
    else:
        results['mediapipe'] = {
            'found': False,
            'time_ms': float(mp_time_ms)
        }

    # OpenCV Haar analysis
    t1 = time.perf_counter()
    cv_faces = detect_faces_opencv(image)
    cv_time_ms = (time.perf_counter() - t1) * 1000.0
    if cv_faces:
        first = list(cv_faces.values())[0]
        bbox = first.get('facial_area')
        score = float(first.get('score', 0.0))
        metrics = _compute_bbox_metrics(image, bbox)
        results['opencv_haar'] = {
            'found': True,
            'time_ms': float(cv_time_ms),
            'score': score,
            **metrics
        }
    else:
        results['opencv_haar'] = {
            'found': False,
            'time_ms': float(cv_time_ms)
        }

    # Simple comparison helpers
    results['comparison'] = {
        'faster': 'mediapipe' if results['mediapipe']['time_ms'] <= results['opencv_haar']['time_ms'] else 'opencv_haar',
        'both_found_face': bool(results['mediapipe'].get('found') and results['opencv_haar'].get('found'))
    }

    return results



from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
import cv2
import numpy as np
from PIL import Image
import mediapipe as mp
import base64
import io
import os
from typing import Dict

# Cache YOLO model to avoid reloading on each request
_YOLO_MODEL = None
_YOLO_MODEL_NAME = None

def _get_yolo_model():
    global _YOLO_MODEL
    global _YOLO_MODEL_NAME
    if _YOLO_MODEL is not None:
        return _YOLO_MODEL
    try:
        from ultralytics import YOLO
        # Resolve model path; allow override via env var (generic YOLO)
        # Prefer well-known YOLO-FACE checkpoints, try multiple options
        candidates = []
        env_model = os.getenv('YOLO_MODEL') or os.getenv('YOLO_FACE_MODEL')
        if env_model:
            candidates.append(env_model)
        # local models directory
        candidates.append(os.path.join('models', 'yolo11s-face.pt'))
        candidates.append(os.path.join('models', 'yolo11n-face.pt'))
        candidates.append(os.path.join('models', 'yolov8s-face.pt'))
        candidates.append(os.path.join('models', 'yolov8n-face.pt'))
        candidates.append(os.path.join('models', 'yolov5s-face.pt'))
        # auto-download names
        candidates.append('yolov8n-face.pt')
        candidates.append('yolov8s-face.pt')
        candidates.append('yolov5s-face.pt')
        candidates.append('yolo11n-face.pt')
        candidates.append('yolo11s-face.pt')
        last_error = None
        for cand in candidates:
            if not cand:
                continue
            try:
                # If local path with separator, ensure it exists
                if (os.path.sep in cand or '/' in cand or '\\' in cand) and not os.path.isfile(cand):
                    continue
                _YOLO_MODEL = YOLO(cand)
                _YOLO_MODEL_NAME = cand
                return _YOLO_MODEL
            except Exception as e:
                last_error = e
                continue
        # Final fallback to yolov8n-face.pt
        try:
            _YOLO_MODEL = YOLO('yolov8n-face.pt')
            _YOLO_MODEL_NAME = 'yolov8n-face.pt'
            return _YOLO_MODEL
        except Exception as e:
            print(f"Failed to load any YOLO face model. Last error: {e or last_error}")
            return None
    except Exception as e:
        print(f"Error loading YOLO model: {e}")
        return None

def get_yolo_model_name() -> str:
    """Return the name/path of the loaded YOLO model, or an empty string."""
    try:
        return _YOLO_MODEL_NAME or ""
    except Exception:
        return ""

app = Flask(__name__)
CORS(app)

# Global variable to store the uploaded face features
uploaded_face_features = None

def process_image(image_data):
    """Process image data from base64 string"""
    # Remove data URL prefix if present
    if ',' in image_data:
        image_data = image_data.split(',')[1]
    
    # Decode base64 image
    image_bytes = base64.b64decode(image_data)
    image = Image.open(io.BytesIO(image_bytes))
    
    # Convert to RGB if necessary
    if image.mode != 'RGB':
        image = image.convert('RGB')
    
    # Convert to numpy array
    image_array = np.array(image)
    
    return image_array

def detect_faces_yolo(image: np.ndarray) -> Dict[str, dict]:
    """Detect the best face using a YOLO face model (Ultralytics).

    Loads a YOLO face model (configurable) and returns the best face with
    keys: 'score' and 'facial_area' [x1,y1,x2,y2].
    """
    try:
        model = _get_yolo_model()
        if model is None:
            return {}

        # Inference settings tuned for faces
        infer_imgsz = int(os.getenv('YOLO_IMGSZ', os.getenv('YOLO_FACE_IMGSZ', '640')))
        conf_thr = float(os.getenv('YOLO_CONF', os.getenv('YOLO_FACE_CONF', '0.25')))
        iou_thr = float(os.getenv('YOLO_IOU', os.getenv('YOLO_FACE_IOU', '0.5')))

        # Run inference (Ultralytics accepts numpy arrays in RGB)
        results = model.predict(image, imgsz=infer_imgsz, conf=conf_thr, iou=iou_thr, agnostic_nms=False, verbose=False)
        if not results:
            return {}

        # Take first image's results
        res = results[0]
        boxes = getattr(res, 'boxes', None)
        # Retry with more permissive settings if initial pass found no boxes
        if boxes is None or len(boxes) == 0:
            try:
                retry_imgsz = max(640, int(infer_imgsz * 1.5))
                retry_imgsz = min(1280, retry_imgsz)
                retry_conf = min(0.20, conf_thr * 0.7)
                retry_iou = max(0.45, iou_thr * 0.9)
                results = model.predict(image, imgsz=retry_imgsz, conf=retry_conf, iou=retry_iou, agnostic_nms=False, verbose=False)
                if not results:
                    return {}
                res = results[0]
                boxes = getattr(res, 'boxes', None)
                if boxes is None or len(boxes) == 0:
                    return {}
            except Exception:
                return {}

        # Select best face by combined score: confidence + area + center proximity
        h, w = image.shape[0], image.shape[1]
        img_area = float(max(1, w * h))
        cx_img, cy_img = w / 2.0, h / 2.0

        best_metric = -1.0
        best_score = 0.0
        best_bbox = None
        for b in boxes:
            xyxy = b.xyxy.cpu().numpy()[0]
            score = float(b.conf.cpu().numpy()[0] if getattr(b, 'conf', None) is not None else 0.0)
            x1, y1, x2, y2 = [int(max(0, v)) for v in xyxy]
            if x2 <= x1 or y2 <= y1:
                continue
            bw = x2 - x1
            bh = y2 - y1
            area_ratio = (bw * bh) / img_area
            cx = x1 + bw / 2.0
            cy = y1 + bh / 2.0
            dist = np.hypot(cx - cx_img, cy - cy_img)
            max_dist = np.hypot(cx_img, cy_img)
            center_bonus = 1.0 - (dist / max_dist if max_dist > 0 else 0.0)
            # Weighted metric: emphasize confidence, then area, then center
            metric = (score * 0.7) + (min(area_ratio, 0.25) * 0.25) + (max(0.0, center_bonus) * 0.05)
            if metric > best_metric:
                best_metric = metric
                best_score = score
                best_bbox = [x1, y1, x2, y2]

        if best_bbox is None:
            return {}

        # Optional padding around bbox to include full face context
        pad_ratio = float(os.getenv('YOLO_PAD', os.getenv('YOLO_FACE_PAD', '0.06')))
        if pad_ratio > 0:
            x1, y1, x2, y2 = best_bbox
            bw = x2 - x1
            bh = y2 - y1
            px = int(bw * pad_ratio)
            py = int(bh * pad_ratio)
            x1 = max(0, x1 - px)
            y1 = max(0, y1 - py)
            x2 = min(w - 1, x2 + px)
            y2 = min(h - 1, y2 + py)
            best_bbox = [x1, y1, x2, y2]

        return {
            'face_0': {
                'score': float(best_score),
                'facial_area': [int(v) for v in best_bbox]
            }
        }
    except Exception as e:
        print(f"Error in YOLO face detection: {e}")
        return {}

def detect_faces(image: np.ndarray) -> Dict[str, dict]:
    """Try YOLO first, then fall back to MediaPipe if no face is found."""
    try:
        faces = detect_faces_yolo(image) or {}
        if faces:
            return faces
    except Exception:
        pass
    # Fallback to MediaPipe (more permissive for uploads/metrics)
    try:
        # Use a slightly lower confidence and looser area gating
        return detect_faces_mediapipe_custom(image, min_confidence=0.5) or {}
    except Exception:
        return {}

def detect_faces_mediapipe(image):
    """Detect the best face using MediaPipe FaceDetection and return one face.

    Returns a dict similar to detect_faces_opencv with one entry 'face_0'
    containing keys: 'score' (float 0..1) and 'facial_area' [x1, y1, x2, y2].
    """
    try:
        # MediaPipe expects RGB input; our image is RGB already
        height, width = image.shape[0], image.shape[1]

        mp_fd = mp.solutions.face_detection
        # model_selection=1 is for faces further from the camera; 0 for close-range
        # min_detection_confidence controls filtering of weak detections
        with mp_fd.FaceDetection(model_selection=1, min_detection_confidence=0.6) as detector:
            results = detector.process(image)

        if not results or not results.detections:
            return {}

        best_score = 0.0
        best_bbox = None

        for det in results.detections:
            # Confidence score
            score = 0.0
            if det.score and len(det.score) > 0:
                score = float(det.score[0])

            # Bounding box in relative coordinates
            rel = det.location_data.relative_bounding_box
            x = int(max(0, rel.xmin) * width)
            y = int(max(0, rel.ymin) * height)
            w = int(max(0, rel.width) * width)
            h = int(max(0, rel.height) * height)

            # Convert to [x1, y1, x2, y2] and clamp to image bounds
            x1 = max(0, x)
            y1 = max(0, y)
            x2 = min(width - 1, x + w)
            y2 = min(height - 1, y + h)

            # Keep only reasonable boxes
            if x2 <= x1 or y2 <= y1:
                continue

            # Collect keypoints (landmarks) in absolute pixels if available
            keypoints = []
            if det.location_data and det.location_data.relative_keypoints:
                for kp in det.location_data.relative_keypoints:
                    keypoints.append([
                        int(kp.x * width),
                        int(kp.y * height)
                    ])

            # Track best by score, tie-breaker by area
            area = (x2 - x1) * (y2 - y1)
            if score > best_score or (abs(score - best_score) < 1e-6 and best_bbox is not None and area > (best_bbox[2]-best_bbox[0])*(best_bbox[3]-best_bbox[1])):
                best_score = score
                best_bbox = [x1, y1, x2, y2]
                best_keypoints = keypoints

        if best_bbox is None:
            return {}

        # Enforce full-face constraints
        x1, y1, x2, y2 = best_bbox
        width, height = image.shape[1], image.shape[0]
        face_w = x2 - x1
        face_h = y2 - y1
        area_ratio = (face_w * face_h) / float(width * height) if width * height > 0 else 0.0
        pad_x = int(0.02 * width)
        pad_y = int(0.02 * height)
        touches_border = (x1 <= pad_x) or (y1 <= pad_y) or (x2 >= width - pad_x) or (y2 >= height - pad_y)
        if area_ratio < 0.06 or touches_border:
            # Not a full-face capture
            return {}

        return {
            'face_0': {
                'score': float(best_score),
                'facial_area': [int(v) for v in best_bbox],
                'keypoints': best_keypoints if 'best_keypoints' in locals() else []
            }
        }
    except Exception as e:
        print(f"Error in MediaPipe face detection: {e}")
        return {}

def detect_faces_mediapipe_custom(image, min_confidence: float = 0.6):
    """MediaPipe FaceDetection with adjustable min_detection_confidence for flexible use (e.g., metrics).

    Returns a dict with one best 'face_0' when passing quality checks; otherwise empty dict.
    """
    try:
        height, width = image.shape[0], image.shape[1]
        mp_fd = mp.solutions.face_detection
        min_conf = max(0.1, min(0.99, float(min_confidence)))
        with mp_fd.FaceDetection(model_selection=1, min_detection_confidence=min_conf) as detector:
            results = detector.process(image)
        if not results or not results.detections:
            return {}
        best_score = 0.0
        best_bbox = None
        for det in results.detections:
            score = float(det.score[0]) if (det.score and len(det.score) > 0) else 0.0
            rel = det.location_data.relative_bounding_box
            x = int(max(0, rel.xmin) * width)
            y = int(max(0, rel.ymin) * height)
            w = int(max(0, rel.width) * width)
            h = int(max(0, rel.height) * height)
            x1 = max(0, x)
            y1 = max(0, y)
            x2 = min(width - 1, x + w)
            y2 = min(height - 1, y + h)
            if x2 <= x1 or y2 <= y1:
                continue
            area = (x2 - x1) * (y2 - y1)
            if score > best_score or (abs(score - best_score) < 1e-6 and best_bbox is not None and area > (best_bbox[2]-best_bbox[0])*(best_bbox[3]-best_bbox[1])):
                best_score = score
                best_bbox = [x1, y1, x2, y2]
        if best_bbox is None:
            return {}
        # Looser quality checks for metrics
        x1, y1, x2, y2 = best_bbox
        face_w = x2 - x1
        face_h = y2 - y1
        area_ratio = (face_w * face_h) / float(width * height) if width * height > 0 else 0.0
        if area_ratio < 0.03:  # more permissive than enrollment path
            return {}
        return {
            'face_0': {
                'score': float(best_score),
                'facial_area': [int(v) for v in best_bbox]
            }
        }
    except Exception as e:
        print(f"Error in MediaPipe custom detection: {e}")
        return {}

def detect_faces_mediapipe_any(image, min_confidence: float = 0.3):
    """MediaPipe detection without strict full-face gating. Returns best face if any."""
    try:
        height, width = image.shape[0], image.shape[1]
        mp_fd = mp.solutions.face_detection
        min_conf = max(0.05, min(0.99, float(min_confidence)))
        with mp_fd.FaceDetection(model_selection=1, min_detection_confidence=min_conf) as detector:
            results = detector.process(image)
        if not results or not results.detections:
            return {}
        best_score = 0.0
        best_bbox = None
        for det in results.detections:
            score = float(det.score[0]) if (det.score and len(det.score) > 0) else 0.0
            rel = det.location_data.relative_bounding_box
            x = int(max(0, rel.xmin) * width)
            y = int(max(0, rel.ymin) * height)
            w = int(max(0, rel.width) * width)
            h = int(max(0, rel.height) * height)
            x1 = max(0, x)
            y1 = max(0, y)
            x2 = min(width - 1, x + w)
            y2 = min(height - 1, y + h)
            if x2 <= x1 or y2 <= y1:
                continue
            area = (x2 - x1) * (y2 - y1)
            if score > best_score or (abs(score - best_score) < 1e-6 and best_bbox is not None and area > (best_bbox[2]-best_bbox[0])*(best_bbox[3]-best_bbox[1])):
                best_score = score
                best_bbox = [x1, y1, x2, y2]
        if best_bbox is None:
            return {}
        return {
            'face_0': {
                'score': float(best_score),
                'facial_area': [int(v) for v in best_bbox]
            }
        }
    except Exception as e:
        print(f"Error in MediaPipe any detection: {e}")
        return {}

def extract_face_features(image, face_rect):
    """Extract face features using OpenCV's LBPH face recognizer"""
    try:
        x, y, w, h = face_rect
        face_roi = image[y:y+h, x:x+w]
        
        # Resize face to standard size
        face_resized = cv2.resize(face_roi, (100, 100))
        
        # Convert to grayscale
        face_gray = cv2.cvtColor(face_resized, cv2.COLOR_RGB2GRAY)
        
        # Apply histogram equalization
        face_equalized = cv2.equalizeHist(face_gray)
        
        # Extract LBP features (simplified)
        # For a more robust solution, we'll use the face region itself as features
        return face_equalized.flatten()
    except Exception as e:
        print(f"Error extracting face features: {e}")
        return None

def compare_face_features(features1, features2, threshold=0.75):
    """Compare two face feature vectors using correlation"""
    try:
        if features1 is None or features2 is None:
            return False, 0.0
        
        # Normalize the features
        features1_norm = features1 / np.linalg.norm(features1)
        features2_norm = features2 / np.linalg.norm(features2)
        
        # Calculate correlation coefficient
        correlation = np.corrcoef(features1_norm, features2_norm)[0, 1]
        
        # Handle NaN case
        if np.isnan(correlation):
            return False, 0.0
        
        # Convert correlation to similarity (0-1 scale)
        similarity = (correlation + 1) / 2
        
        # Ensure we return proper Python types
        is_match = bool(similarity > threshold)
        similarity_float = float(similarity)
        
        return is_match, similarity_float
    except Exception as e:
        print(f"Error comparing faces: {e}")
        return False, 0.0

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/metrics')
def metrics_page():
    return render_template('metrics.html')

@app.route('/upload', methods=['POST'])
def upload_image():
    global uploaded_face_features
    
    try:
        data = request.get_json()
        image_data = data.get('image')
        
        if not image_data:
            return jsonify({'error': 'No image data provided'}), 400
        
        # Process the uploaded image
        image = process_image(image_data)
        
        # Detect faces using YOLO (fallback to MediaPipe if needed)
        faces = detect_faces(image)
        
        if not faces:
            # Check if a partial/incomplete face is present to give clearer guidance
            partial = detect_faces_mediapipe_any(image, min_confidence=0.3) or {}
            partial_faces = []
            if partial:
                for face_id, face_data in partial.items():
                    partial_faces.append({
                        'id': face_id,
                        'confidence': float(face_data.get('score', 0.0)),
                        'bbox': [int(x) for x in face_data.get('facial_area', [])]
                    })
            return jsonify({
                'success': False,
                'faces_detected': len(partial_faces),
                'faces': partial_faces,
                'message': 'Face not full. Please center your face fully within the frame.'
            }), 200
        
        # Extract features from the first (and only) detected face
        first_face = list(faces.values())[0]
        face_rect = first_face['facial_area']
        x, y, x2, y2 = face_rect
        w, h = x2 - x, y2 - y
        
        face_features = extract_face_features(image, (x, y, w, h))
        
        if face_features is None:
            return jsonify({'error': 'Could not extract face features'}), 400
        
        # Store the face features for comparison
        uploaded_face_features = face_features
        
        # Prepare face detection results
        face_results = []
        for i, (face_id, face_data) in enumerate(faces.items()):
            face_results.append({
                'id': face_id,
                'confidence': float(face_data['score']),
                'bbox': [int(x) for x in face_data['facial_area']]  # Convert numpy int32 to Python int
            })
        
        # Get confidence for message
        confidence = face_data['score']
        
        return jsonify({
            'success': True,
            'faces_detected': len(faces),
            'faces': face_results,
            'message': f'Image uploaded and best face detected successfully (confidence: {confidence:.1%})'
        })
        
    except Exception as e:
        return jsonify({'error': f'Error processing image: {str(e)}'}), 500

@app.route('/compare', methods=['POST'])
def compare_faces():
    global uploaded_face_features
    
    if uploaded_face_features is None:
        return jsonify({'error': 'No uploaded face to compare with'}), 400
    
    try:
        data = request.get_json()
        image_data = data.get('image')
        
        if not image_data:
            return jsonify({'error': 'No image data provided'}), 400
        
        # Process the camera image
        image = process_image(image_data)
        
        # Detect faces in camera image using MediaPipe (verification uses MediaPipe)
        faces = detect_faces_mediapipe(image)
        
        if not faces:
            # If a partial face exists, inform the user accordingly and provide bbox for guidance
            partial = detect_faces_mediapipe_any(image, min_confidence=0.3) or {}
            if partial:
                first = list(partial.values())[0]
                x1, y1, x2, y2 = first.get('facial_area', [0,0,0,0])
                return jsonify({
                    'match': False,
                    'message': 'Face not full. Please align your face within the guide circle.',
                    'bbox': [int(x1), int(y1), int(x2), int(y2)]
                })
            return jsonify({'match': False, 'message': 'No faces detected in camera'})
        
        # Extract features from the first detected face (aligned by bbox)
        first_face = list(faces.values())[0]
        face_rect = first_face['facial_area']
        x, y, x2, y2 = face_rect
        w, h = x2 - x, y2 - y
        
        camera_face_features = extract_face_features(image, (x, y, w, h))
        
        if camera_face_features is None:
            return jsonify({'match': False, 'message': 'Could not extract face features from camera'})
        
        # Compare faces
        is_match, similarity = compare_face_features(uploaded_face_features, camera_face_features)
        
        return jsonify({
            'match': bool(is_match),
            'confidence': float(similarity),
            'distance': float(1 - similarity),
            'bbox': [int(x), int(y), int(x2), int(y2)],
            'face_confidence': float(first_face.get('score', 0.0))
        })
        
    except Exception as e:
        return jsonify({'error': f'Error comparing faces: {str(e)}'}), 500

@app.route('/metrics/analyze-image', methods=['POST'])
def metrics_analyze_image():
    try:
        data = request.get_json()
        image_data = data.get('image') if data else None
        if not image_data:
            return jsonify({'error': 'No image data provided'}), 400
        image = process_image(image_data)
        # Lazy import to avoid circulars
        from metrics import analyze_image_with_both_algorithms
        results = analyze_image_with_both_algorithms(image)
        return jsonify(results)
    except Exception as e:
        return jsonify({'error': f'Error analyzing image: {str(e)}'}), 500

@app.route('/metrics/verify-images', methods=['POST'])
def metrics_verify_images():
    """Verification metrics using MediaPipe for both base and probe, then feature comparison."""
    try:
        data = request.get_json()
        base_image_data = (data or {}).get('base_image')
        probe_image_data = (data or {}).get('probe_image')
        if not base_image_data or not probe_image_data:
            return jsonify({'error': 'Both base_image and probe_image are required'}), 400

        base_img = process_image(base_image_data)
        probe_img = process_image(probe_image_data)

        # Detect both base and probe with MediaPipe using a slightly lower confidence for metrics
        base_faces = detect_faces_mediapipe_custom(base_img, min_confidence=0.5) or {}
        probe_faces = detect_faces_mediapipe_custom(probe_img, min_confidence=0.5) or {}

        base_info = {'found': False}
        probe_info = {'found': False}
        is_match = False
        similarity = 0.0
        distance = 1.0

        if base_faces:
            bf = list(base_faces.values())[0]
            x1, y1, x2, y2 = bf['facial_area']
            base_feat = extract_face_features(base_img, (x1, y1, x2 - x1, y2 - y1))
            base_info = {
                'found': True,
                'bbox': [int(x1), int(y1), int(x2), int(y2)],
                'score': float(bf.get('score', 0.0))
            }
        else:
            base_feat = None

        if probe_faces:
            pf = list(probe_faces.values())[0]
            x1, y1, x2, y2 = pf['facial_area']
            probe_feat = extract_face_features(probe_img, (x1, y1, x2 - x1, y2 - y1))
            probe_info = {
                'found': True,
                'bbox': [int(x1), int(y1), int(x2), int(y2)],
                'score': float(pf.get('score', 0.0))
            }
        else:
            probe_feat = None

        if base_feat is not None and probe_feat is not None:
            is_match, similarity = compare_face_features(base_feat, probe_feat)
            distance = float(1.0 - float(similarity))

        return jsonify({
            'base': base_info,
            'probe': probe_info,
            'match': bool(is_match),
            'similarity': float(similarity),
            'distance': float(distance)
        })
    except Exception as e:
        return jsonify({'error': f'Error verifying images: {str(e)}'}), 500

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)
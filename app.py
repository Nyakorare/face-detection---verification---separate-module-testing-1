from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
import cv2
import numpy as np
from PIL import Image
import mediapipe as mp
import base64
import io
import os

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

def detect_faces_opencv(image):
    """Detect faces using OpenCV's Haar Cascade"""
    try:
        # Convert to grayscale for face detection
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        
        # Load the Haar cascade for face detection
        face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
        
        # Detect faces with stricter parameters to reduce false positives
        faces = face_cascade.detectMultiScale(
            gray, 
            scaleFactor=1.1,   # Less sensitive scaling (higher = more strict)
            minNeighbors=5,    # Higher threshold (more strict)
            minSize=(50, 50),  # Larger minimum size (more strict)
            flags=cv2.CASCADE_SCALE_IMAGE
        )
        
        print(f"OpenCV detected {len(faces)} raw faces, applying confidence filtering...")
        
        # Find the best face (highest confidence) for one-to-one comparison
        best_face = None
        best_confidence = 0
        best_face_data = None
        
        for i, (x, y, w, h) in enumerate(faces):
            # Calculate confidence based on face size, position, and aspect ratio
            face_area = w * h
            image_area = gray.shape[0] * gray.shape[1]
            area_ratio = face_area / image_area if image_area > 0 else 0
            
            # Calculate aspect ratio (faces are typically wider than tall)
            aspect_ratio = w / h if h > 0 else 0
            
            # More realistic confidence calculation
            # Base confidence starts lower and requires good conditions
            base_confidence = 0.3  # Start lower
            
            # Size factor (larger faces get higher confidence)
            size_factor = min(area_ratio * 10, 0.4)  # Max 0.4 boost for size
            
            # Aspect ratio factor (faces should be roughly square to slightly wide)
            aspect_factor = 0.0
            if 0.7 <= aspect_ratio <= 1.3:  # Good face aspect ratio
                aspect_factor = 0.2
            elif 0.5 <= aspect_ratio <= 1.5:  # Acceptable aspect ratio
                aspect_factor = 0.1
            
            # Position factor (faces in center get slight boost)
            center_x = gray.shape[1] / 2
            center_y = gray.shape[0] / 2
            face_center_x = x + w / 2
            face_center_y = y + h / 2
            distance_from_center = ((face_center_x - center_x) ** 2 + (face_center_y - center_y) ** 2) ** 0.5
            max_distance = ((gray.shape[1] / 2) ** 2 + (gray.shape[0] / 2) ** 2) ** 0.5
            position_factor = max(0, 0.1 * (1 - distance_from_center / max_distance))
            
            # Calculate final confidence (0.3 to 0.95 range)
            confidence = min(base_confidence + size_factor + aspect_factor + position_factor, 0.95)
            
            print(f"Face {i}: confidence={confidence:.2f}, size={w}x{h}, aspect={aspect_ratio:.2f}")
            
            # Only consider faces with reasonable confidence
            if confidence >= 0.6 and confidence > best_confidence:
                best_face = i
                best_confidence = confidence
                best_face_data = {
                    'score': float(confidence),
                    'facial_area': [int(x), int(y), int(x+w), int(y+h)]
                }
        
        # Only return the best face
        face_results = {}
        if best_face is not None:
            face_results[f'face_0'] = best_face_data
            print(f"Selected best face {best_face} with confidence {best_confidence:.2f}")
        else:
            print("No suitable face found (all faces below 60% confidence)")
        
        return face_results
    except Exception as e:
        print(f"Error in OpenCV face detection: {e}")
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
        
        # Detect faces using MediaPipe (upload path)
        faces = detect_faces_mediapipe(image)
        
        if not faces:
            return jsonify({'error': 'No faces detected in uploaded image'}), 400
        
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
        
        # Detect faces in camera image using OpenCV Haar (verification step as requested)
        faces = detect_faces_opencv(image)
        
        if not faces:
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
    """Verification metrics using OpenCV Haar on two images and feature comparison."""
    try:
        data = request.get_json()
        base_image_data = (data or {}).get('base_image')
        probe_image_data = (data or {}).get('probe_image')
        if not base_image_data or not probe_image_data:
            return jsonify({'error': 'Both base_image and probe_image are required'}), 400

        base_img = process_image(base_image_data)
        probe_img = process_image(probe_image_data)

        # Detect with Haar
        base_faces = detect_faces_opencv(base_img) or {}
        probe_faces = detect_faces_opencv(probe_img) or {}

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
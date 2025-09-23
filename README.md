# Face Detection & Recognition Web Application

A Python Flask web application that provides face detection using OpenCV and face recognition using live camera feed. Users can upload an image to detect faces, then use their webcam to compare faces in real-time.

## Features

- **Face Detection**: YOLOv8 face model (uploads, verification, and metrics)
- **Face Recognition**: Compares uploaded face with live camera feed using MediaPipe detection and correlation-based matcher
- **Real-time Processing**: Live camera feed with instant face comparison
- **Modern UI**: Beautiful, responsive web interface with drag-and-drop file upload
- **Confidence Scoring**: Shows confidence levels and distance metrics for face matches

## Prerequisites

- Python 3.7 or higher
- Webcam access
- Modern web browser with camera support

## Installation

1. **Clone or download this repository**

2. **Install Python dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Note**: This application uses MediaPipe and a YOLO face model via Ultralytics. The YOLO model file `yolov8n-face.pt` will be auto-downloaded by Ultralytics if not present.

## Usage

1. **Start the Flask application**:
   ```bash
   python app.py
   ```

2. **Open your web browser** and navigate to:
   ```
   http://localhost:5000
   ```

3. **Upload an image**:
   - Click the upload area or drag and drop an image file
   - The application will detect faces using RetinaFace
   - Face detection results will be displayed with confidence scores

4. **Start face recognition**:
   - Click "Start Camera" to access your webcam
   - Click "Capture & Compare" to compare the live camera feed with the uploaded face
   - Results will show match status, confidence level, and distance metrics

## How It Works

### Face Detection (YOLOv8)
- Upload uses YOLOv8 face detection (Ultralytics)
- Metrics page compares MediaPipe vs YOLOv8 on the same image
- Detectors return one best face with confidence and bbox [x1,y1,x2,y2]

### Face Verification (MediaPipe + correlation)
- Live camera uses MediaPipe FaceDetection to find the face
- Extracts simple grayscale-equalized features from face ROI
- Compares uploaded vs camera features using correlation (converted to 0–1 similarity)
- Threshold configurable (default ≈ 0.75)

### Web Interface
- Modern, responsive design with drag-and-drop file upload
- Real-time camera feed display
- Live face comparison with visual feedback
- Confidence bars and detailed match information

## API Endpoints

- `GET /` - Serves the main web interface
- `POST /upload` - Uploads and processes an image for face detection (YOLOv8)
- `POST /compare` - Compares live camera feed with uploaded face (MediaPipe + correlation)

## Troubleshooting

### Camera Access Issues
- Ensure your browser has camera permissions
- Try refreshing the page and allowing camera access when prompted
- Check if other applications are using the camera

### Installation Issues
- All dependencies should install without issues using pip
- If OpenCV installation fails, try: `pip install opencv-python-headless` as an alternative

### Performance Issues
- Face recognition can be CPU intensive
- Try reducing camera resolution in the code if needed
- Close other applications to free up system resources

## File Structure

```
deepface-test1/
├── app.py                 # Main Flask application
├── requirements.txt       # Python dependencies
├── run.bat               # Windows startup script
├── templates/
│   └── index.html        # Web interface
└── README.md             # This file
```

## Dependencies

- **Flask**: Web framework
- **Flask-CORS**: Cross-origin resource sharing
- **OpenCV**: Computer vision library (includes face detection)
- **Pillow**: Image processing
- **NumPy**: Numerical computing

## License

This project is open source and available under the MIT License.

## Contributing

Feel free to submit issues, feature requests, or pull requests to improve this application.

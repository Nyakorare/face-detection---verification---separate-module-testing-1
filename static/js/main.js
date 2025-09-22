let cameraStream = null;
let uploadedFaceEncoding = null;
let isComparing = false;
let autoCompareInterval = null;
let sessionActive = false;
let sessionResults = [];
const SESSION_DURATION_MS = 5000;
const SAMPLE_INTERVAL_MS = 300;

// DOM elements
const uploadArea = document.getElementById('uploadArea');
const fileInput = document.getElementById('fileInput');
const uploadStatus = document.getElementById('uploadStatus');
const faceInfo = document.getElementById('faceInfo');
const cameraVideo = document.getElementById('cameraVideo');
const cameraCanvas = document.getElementById('cameraCanvas');
const cameraOverlay = document.getElementById('cameraOverlay');
const startCameraBtn = document.getElementById('startCamera');
const stopCameraBtn = document.getElementById('stopCamera');
const cameraStatus = document.getElementById('cameraStatus');
const recognitionResult = document.getElementById('recognitionResult');

uploadArea.addEventListener('click', () => fileInput.click());
uploadArea.addEventListener('dragover', (e) => {
  e.preventDefault();
});
uploadArea.addEventListener('dragleave', () => {});
uploadArea.addEventListener('drop', (e) => {
  e.preventDefault();
  const files = e.dataTransfer.files;
  if (files.length > 0) handleFileUpload(files[0]);
});

fileInput.addEventListener('change', (e) => {
  if (e.target.files.length > 0) handleFileUpload(e.target.files[0]);
});

startCameraBtn.addEventListener('click', startCamera);
stopCameraBtn.addEventListener('click', stopCamera);

async function handleFileUpload(file) {
  if (!file.type.startsWith('image/')) {
    showStatus(uploadStatus, 'Please select a valid image file.', 'error');
    return;
  }
  showStatus(uploadStatus, 'Processing image...', 'info');
  const reader = new FileReader();
  reader.onload = async (e) => {
    try {
      const response = await fetch('/upload', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ image: e.target.result })
      });
      const result = await response.json();
      if (result.success) {
        showStatus(uploadStatus, result.message, 'success');
        showFaceInfo(result);
        uploadedFaceEncoding = true;
      } else {
        showStatus(uploadStatus, result.error, 'error');
      }
    } catch (error) {
      showStatus(uploadStatus, 'Error uploading image: ' + error.message, 'error');
    }
  };
  reader.readAsDataURL(file);
}

function showFaceInfo(result) {
  const faceInfoDiv = document.getElementById('faceInfo');
  if (result.faces_detected === 0) {
    faceInfoDiv.innerHTML = `
      <div class="bg-gradient-to-r from-red-400 to-red-500 text-white rounded-lg p-4 text-center">
        <h3 class="font-semibold">⚠️ No Faces Detected</h3>
        <p>Try uploading a clearer image with better lighting</p>
        <p>Make sure the face is clearly visible and not too small</p>
      </div>`;
    faceInfoDiv.classList.remove('hidden');
    return;
  }
  const html = `
    <div class="bg-gradient-to-r from-indigo-500 to-purple-600 text-white rounded-lg p-4 text-center">
      <h3 class="font-semibold mb-1">🎯 Best Face Selected!</h3>
      <p>Best face detected for comparison</p>
    </div>
    <button class="mt-3 px-4 py-2 rounded-full bg-indigo-600 text-white" onclick="toggleFaceDetails()">Show Details</button>
    <div id="faceDetails" class="hidden mt-3">
      <div class="bg-white rounded-lg p-4 shadow">
        <h3 class="text-lg font-semibold mb-2">📊 Face Analysis</h3>
        <div class="flex flex-wrap gap-4">
          ${result.faces.map((face, index) => `
            <div class="bg-gray-50 rounded-lg border p-4 text-center min-w-[150px]">
              <h4 class="font-medium">Selected Face</h4>
              <div id="faceImage${index}"></div>
              <div class="text-sm text-gray-600 mt-2">
                <p><strong>Confidence:</strong> ${(face.confidence * 100).toFixed(1)}%</p>
                <div class="w-full h-2 bg-gray-200 rounded mt-1">
                  <div class="h-2 rounded bg-gradient-to-r from-red-400 via-yellow-300 to-green-500" style="width: ${face.confidence * 100}%"></div>
                </div>
                <p class="mt-1"><strong>Position:</strong> (${face.bbox[0]}, ${face.bbox[1]})</p>
                <p><strong>Size:</strong> ${face.bbox[2] - face.bbox[0]} × ${face.bbox[3] - face.bbox[1]}px</p>
                <p><strong>Status:</strong> Ready for camera comparison</p>
              </div>
            </div>
          `).join('')}
        </div>
      </div>
    </div>`;
  faceInfoDiv.innerHTML = html;
  faceInfoDiv.classList.remove('hidden');
  cropAndDisplayFaces(result.faces);
}

function toggleFaceDetails() {
  const detailsDiv = document.getElementById('faceDetails');
  const btn = document.querySelector('#faceInfo button');
  const isHidden = detailsDiv.classList.contains('hidden');
  detailsDiv.classList.toggle('hidden');
  btn.textContent = isHidden ? 'Hide Details' : 'Show Details';
}

function cropAndDisplayFaces(faces) {
  const file = fileInput.files[0];
  if (!file) return;
  const reader = new FileReader();
  reader.onload = function(e) {
    const img = new Image();
    img.onload = function() {
      faces.forEach((face, index) => {
        const canvas = document.createElement('canvas');
        const ctx = canvas.getContext('2d');
        const x = face.bbox[0];
        const y = face.bbox[1];
        const width = face.bbox[2] - face.bbox[0];
        const height = face.bbox[3] - face.bbox[1];
        canvas.width = width;
        canvas.height = height;
        ctx.drawImage(img, x, y, width, height, 0, 0, width, height);
        const faceImageDiv = document.getElementById(`faceImage${index}`);
        if (faceImageDiv) {
          faceImageDiv.innerHTML = `<img class="max-w-[120px] max-h-[120px] rounded border-2 border-indigo-400 mt-2" src="${canvas.toDataURL()}" alt="Face ${index + 1}">`;
        }
      });
    };
    img.src = e.target.result;
  };
  reader.readAsDataURL(file);
}

async function startCamera() {
  try {
    cameraStream = await navigator.mediaDevices.getUserMedia({ video: { width: { ideal: 640 }, height: { ideal: 480 } } });
    cameraVideo.srcObject = cameraStream;
    cameraVideo.onloadedmetadata = () => {
      cameraOverlay.width = cameraVideo.videoWidth;
      cameraOverlay.height = cameraVideo.videoHeight;
      cameraOverlay.style.width = cameraVideo.clientWidth + 'px';
      cameraOverlay.style.height = cameraVideo.clientHeight + 'px';
    };
    startCameraBtn.disabled = true;
    stopCameraBtn.disabled = false;
    showStatus(cameraStatus, 'Camera started successfully', 'success');
    startVerificationSession();
  } catch (error) {
    showStatus(cameraStatus, 'Error accessing camera: ' + error.message, 'error');
  }
}

function stopCamera() {
  if (cameraStream) {
    cameraStream.getTracks().forEach(track => track.stop());
    cameraStream = null;
    cameraVideo.srcObject = null;
  }
  startCameraBtn.disabled = false;
  stopCameraBtn.disabled = true;
  endVerificationSession(true);
  const ctx = cameraOverlay.getContext('2d');
  ctx.clearRect(0, 0, cameraOverlay.width, cameraOverlay.height);
  showStatus(cameraStatus, 'Camera stopped', 'info');
  recognitionResult.innerHTML = '';
  const details = document.getElementById('compareDetails');
  if (details) details.remove();
}

async function captureAndCompare() {
  if (!uploadedFaceEncoding) {
    showStatus(recognitionResult, 'Please upload an image first', 'error');
    return;
  }
  if (isComparing) return;
  isComparing = true;
  try {
    const canvas = cameraCanvas;
    const context = canvas.getContext('2d');
    canvas.width = cameraVideo.videoWidth;
    canvas.height = cameraVideo.videoHeight;
    context.drawImage(cameraVideo, 0, 0);
    const imageData = canvas.toDataURL('image/jpeg', 0.8);
    const response = await fetch('/compare', {
      method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ image: imageData })
    });
    const result = await response.json();
    if (result.error) {
      showStatus(recognitionResult, result.error, 'error');
    } else {
      displayRecognitionResult(result);
      drawLiveBBox(result);
      showCompareDetails(imageData, result);
      sessionResults.push({ match: !!result.match, confidence: Number(result.confidence || 0) });
    }
  } catch (error) {
    showStatus(recognitionResult, 'Error comparing faces: ' + error.message, 'error');
  } finally {
    isComparing = false;
  }
}

function startVerificationSession() {
  if (sessionActive) return;
  sessionActive = true;
  sessionResults = [];
  const startTs = Date.now();
  if (autoCompareInterval) clearInterval(autoCompareInterval);
  autoCompareInterval = setInterval(async () => {
    if (!sessionActive) return;
    if (Date.now() - startTs >= SESSION_DURATION_MS) {
      endVerificationSession(false);
      return;
    }
    await captureAndCompare();
  }, SAMPLE_INTERVAL_MS);
}

function endVerificationSession(forceStop) {
  if (autoCompareInterval) {
    clearInterval(autoCompareInterval);
    autoCompareInterval = null;
  }
  if (!sessionActive) return;
  sessionActive = false;
  if (forceStop) return;
  if (sessionResults.length === 0) {
    showStatus(recognitionResult, 'No samples captured. Try again.', 'error');
    return;
  }
  const matches = sessionResults.filter(r => r.match).length;
  const avgConfidence = sessionResults.reduce((s, r) => s + r.confidence, 0) / sessionResults.length;
  const verdict = matches > (sessionResults.length * 0.6);
  const ctx = cameraOverlay.getContext('2d');
  ctx.clearRect(0, 0, cameraOverlay.width, cameraOverlay.height);
  recognitionResult.innerHTML = `
    <div class="rounded-lg p-4 ${verdict ? 'bg-green-100 text-green-800' : 'bg-red-100 text-red-800'}">
      <h3 class="font-semibold">${verdict ? 'Verification Passed' : 'Verification Failed'}</h3>
      <p><strong>Samples:</strong> ${sessionResults.length}</p>
      <p><strong>Matches:</strong> ${matches}</p>
      <p><strong>Avg confidence:</strong> ${(avgConfidence * 100).toFixed(1)}%</p>
    </div>`;
}

function displayRecognitionResult(result) {
  const confidence = (result.confidence * 100).toFixed(2);
  const matchText = result.match ? 'MATCH FOUND!' : 'No match';
  recognitionResult.innerHTML = `
    <div class="rounded-lg p-4 ${result.match ? 'bg-green-100 text-green-800' : 'bg-red-100 text-red-800'}">
      <h3 class="font-semibold">${matchText}</h3>
      <p><strong>Confidence:</strong> ${confidence}%</p>
      <div class="w-full h-2 bg-gray-200 rounded">
        <div class="h-2 rounded bg-gradient-to-r from-red-400 via-yellow-300 to-green-500" style="width: ${confidence}%"></div>
      </div>
      <p><strong>Distance:</strong> ${result.distance.toFixed(4)}</p>
    </div>`;
}

function drawLiveBBox(result) {
  const ctx = cameraOverlay.getContext('2d');
  ctx.clearRect(0, 0, cameraOverlay.width, cameraOverlay.height);
  if (!result.bbox) return;
  const [x1, y1, x2, y2] = result.bbox;
  const w = x2 - x1;
  const h = y2 - y1;
  ctx.strokeStyle = result.match ? '#22c55e' : '#ef4444';
  ctx.lineWidth = 3;
  ctx.strokeRect(x1, y1, w, h);
  ctx.fillStyle = 'rgba(0,0,0,0.6)';
  ctx.fillRect(x1, Math.max(0, y1 - 24), 160, 22);
  ctx.fillStyle = '#fff';
  ctx.font = '14px Segoe UI, Tahoma, sans-serif';
  ctx.fillText(`${result.match ? 'Match' : 'No match'} ${(result.confidence*100).toFixed(1)}%`, x1 + 6, Math.max(12, y1 - 8));
}

function showCompareDetails(imageData, result) {
  const detailsId = 'compareDetails';
  let details = document.getElementById(detailsId);
  if (!details) {
    details = document.createElement('div');
    details.id = detailsId;
    details.className = 'bg-white rounded-lg p-4 shadow mt-4';
    recognitionResult.parentNode.appendChild(details);
  }
  const [x1, y1, x2, y2] = result.bbox || [0,0,0,0];
  const width = Math.max(0, x2 - x1);
  const height = Math.max(0, y2 - y1);
  const img = new Image();
  img.onload = () => {
    const cropCanvas = document.createElement('canvas');
    const cropCtx = cropCanvas.getContext('2d');
    cropCanvas.width = Math.max(1, width);
    cropCanvas.height = Math.max(1, height);
    if (width > 0 && height > 0) {
      cropCtx.drawImage(img, x1, y1, width, height, 0, 0, width, height);
    }
    details.innerHTML = `
      <h3 class="text-lg font-semibold mb-2">📸 Capture Details</h3>
      <div class="flex flex-wrap gap-4">
        <div class="bg-gray-50 rounded-lg border p-4 text-center">
          <h4 class="font-medium">Captured Frame</h4>
          <img class="max-w-md rounded mt-2" src="${imageData}" alt="Captured frame" />
        </div>
        <div class="bg-gray-50 rounded-lg border p-4 text-center">
          <h4 class="font-medium">Detected Face</h4>
          <img class="max-w-[160px] rounded mt-2 border-2 border-indigo-400" src="${width>0 && height>0 ? cropCanvas.toDataURL() : imageData}" alt="Cropped face" />
          ${result.bbox ? `<div class="text-sm text-gray-600 mt-2">
            <p><strong>Position:</strong> (${x1}, ${y1})</p>
            <p><strong>Size:</strong> ${width} × ${height}px</p>
          </div>` : '<div class="text-sm text-gray-600 mt-2"><p>No face detected in capture.</p></div>'}
        </div>
      </div>`;
  };
  img.src = imageData;
}

function showStatus(element, message, type) {
  const cls = type === 'success' ? 'bg-green-100 text-green-800' : type === 'error' ? 'bg-red-100 text-red-800' : 'bg-blue-100 text-blue-800';
  element.innerHTML = `<div class="rounded-lg p-3 ${cls}">${message}</div>`;
}

window.addEventListener('beforeunload', () => {
  if (cameraStream) cameraStream.getTracks().forEach(track => track.stop());
});



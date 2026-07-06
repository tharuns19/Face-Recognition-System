import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from flask import Flask, request, jsonify, render_template
import cv2
import numpy as np
import pickle
import base64
import time
import torch
from facenet_pytorch import InceptionResnetV1
from utils.preprocess import HaarFaceDetector, crop_and_preprocess

app = Flask(__name__, template_folder='templates', static_folder='../static')

# ── Load models ─────────────────────────────────────────
print("[INFO] Loading FaceNet model...")
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
facenet = InceptionResnetV1(pretrained='vggface2').eval().to(device)
print(f"[INFO] FaceNet ready on {device}")

print("[INFO] Loading KNN model...")
with open("models/face_model.pkl", "rb") as f:
    knn = pickle.load(f)
print("[INFO] KNN ready")

detector = HaarFaceDetector("haarcascade_frontalface_default.xml")
print("[INFO] Haar detector ready")


# ── Helpers ─────────────────────────────────────────────
def get_embedding(face_tensor):
    t = torch.tensor(face_tensor).float().to(device)
    with torch.no_grad():
        emb = facenet(t)
    emb = emb.cpu().numpy().flatten()
    return emb / (np.linalg.norm(emb) + 1e-8)


def predict_identity(embedding, threshold=0.8):
    emb = embedding.reshape(1, -1)
    distances, _ = knn.kneighbors(emb)
    min_dist = distances[0][0]
    label = knn.predict(emb)[0] if min_dist <= threshold else "Unknown"
    return label, float(min_dist)


# ── Routes ───────────────────────────────────────────────
@app.route('/')
def index():
    return render_template('index.html')


@app.route('/recognize', methods=['POST'])
def recognize():
    threshold = float(request.form.get('threshold', 0.8))
    file = request.files.get('image')
    if not file:
        return jsonify({'error': 'No image uploaded'}), 400

    img_bytes = np.frombuffer(file.read(), np.uint8)
    image = cv2.imdecode(img_bytes, cv2.IMREAD_COLOR)
    if image is None:
        return jsonify({'error': 'Could not decode image'}), 400

    t_start = time.time()
    faces = detector.detect(image)
    results = []

    for (x, y, w, h) in faces:
        try:
            tensor = crop_and_preprocess(image, (x, y, w, h))
            embedding = get_embedding(tensor)
            label, dist = predict_identity(embedding, threshold)

            color = (0, 230, 176) if label != "Unknown" else (66, 75, 226)
            cv2.rectangle(image, (x, y), (x + w, y + h), color, 2)
            cv2.putText(image, f"{label} ({dist:.2f})", (x, y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

            results.append({
                'label': label,
                'dist': round(dist, 3),
                'matched': label != "Unknown",
                'bbox': [int(x), int(y), int(w), int(h)],
                'infer_ms': round((time.time() - t_start) * 1000, 1)
            })
        except Exception as e:
            print(f"[ERROR] Face processing failed: {e}")

    total_ms = round((time.time() - t_start) * 1000, 1)

    _, buf = cv2.imencode('.jpg', image)
    img_b64 = base64.b64encode(buf).decode('utf-8')

    return jsonify({
        'image': img_b64,
        'faces': results,
        'total_ms': total_ms,
        'face_count': len(faces)
    })


@app.route('/retrain', methods=['POST'])
def retrain():
    try:
        import subprocess
        result = subprocess.run(
            [sys.executable, 'train_knn.py'],
            capture_output=True, text=True, timeout=300,
            cwd=os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
        )
        # reload the newly trained model
        global knn
        with open("models/face_model.pkl", "rb") as f:
            knn = pickle.load(f)
        return jsonify({'success': True, 'log': result.stdout})
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})


if __name__ == '__main__':
    app.run(debug=False, host='0.0.0.0', port=5000)
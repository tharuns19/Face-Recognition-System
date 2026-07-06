import os
import cv2
import pickle
import numpy as np
import torch
from facenet_pytorch import InceptionResnetV1
from utils.preprocess import HaarFaceDetector, crop_and_preprocess

print("🚀 Starting training with FaceNet (PyTorch)...")

# ── Device ──────────────────────────────────────────────
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"[INFO] Using device: {device}")

# ── Model ───────────────────────────────────────────────
model = InceptionResnetV1(pretrained='vggface2').eval().to(device)

# ── Detector ────────────────────────────────────────────
detector = HaarFaceDetector("haarcascade_frontalface_default.xml")

# ── Dataset ─────────────────────────────────────────────
dataset_path = "dataset"
if not os.path.exists(dataset_path):
    print("❌ Dataset folder not found!")
    exit()

X, y = [], []
seen_files = set()   # ← fix duplicate problem

# ── Embedding helper ────────────────────────────────────
def get_embedding(face_tensor):
    """face_tensor shape: (1, 3, 160, 160) numpy float32"""
    t = torch.tensor(face_tensor).float().to(device)
    with torch.no_grad():
        emb = model(t)           # (1, 512)
    emb = emb.cpu().numpy().flatten()
    emb = emb / (np.linalg.norm(emb) + 1e-8)   # L2 normalize
    return emb

# ── Loop ────────────────────────────────────────────────
for person in sorted(os.listdir(dataset_path)):
    person_path = os.path.join(dataset_path, person)
    if not os.path.isdir(person_path):
        continue

    print(f"\n📁 Processing: {person}")
    count = 0

    for img_name in sorted(os.listdir(person_path)):
        img_path = os.path.join(person_path, img_name)

        # ── skip duplicates by file content hash ──
        try:
            raw = open(img_path, 'rb').read()
            h = hash(raw)
            if h in seen_files:
                print(f"   ⏭  Skipping duplicate: {img_name}")
                continue
            seen_files.add(h)
        except Exception:
            continue

        image = cv2.imread(img_path)
        if image is None:
            print(f"   ⚠️  Cannot read: {img_name}")
            continue

        faces = detector.detect(image)
        if len(faces) == 0:
            print(f"   ⚠️  No face detected: {img_name}")
            continue

        # use only the largest face per image
        largest = max(faces, key=lambda f: f[2] * f[3])
        x, y1, w, h = largest

        try:
            tensor = crop_and_preprocess(image, (x, y1, w, h))
            emb = get_embedding(tensor)

            if np.isnan(emb).any():
                print(f"   ❌ NaN embedding: {img_name}")
                continue

            X.append(emb)
            y.append(person)
            count += 1
            print(f"   ✅ {img_name}  emb[:3]={emb[:3].round(4)}")

        except Exception as e:
            print(f"   ❌ Error {img_name}: {e}")

    print(f"   → {count} samples added for {person}")

# ── Summary ─────────────────────────────────────────────
print(f"\n📊 Total samples: {len(X)}")
if len(X) == 0:
    print("❌ No data collected! Check dataset.")
    exit()

# class balance report
from collections import Counter
for name, cnt in Counter(y).items():
    print(f"   {name}: {cnt} samples")

# ── Train KNN ───────────────────────────────────────────
print("\n🧠 Training KNN...")
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import cross_val_score

X_arr = np.array(X)
y_arr = np.array(y)

# pick k=1 if any class has <3 samples, else k=3
min_samples = min(Counter(y).values())
k = 1 if min_samples < 3 else 3
print(f"[INFO] Using k={k} (min class size = {min_samples})")

knn = KNeighborsClassifier(n_neighbors=k, metric='euclidean')
knn.fit(X_arr, y_arr)

# cross-val if enough data
if len(X_arr) >= 10:
    cv_scores = cross_val_score(knn, X_arr, y_arr, cv=min(5, min_samples))
    print(f"🎯 Cross-val accuracy: {cv_scores.mean()*100:.1f}% ± {cv_scores.std()*100:.1f}%")
else:
    from sklearn.metrics import accuracy_score
    print(f"🎯 Train accuracy: {accuracy_score(y_arr, knn.predict(X_arr))*100:.1f}%")

# ── Save ────────────────────────────────────────────────
os.makedirs("models", exist_ok=True)
with open("models/face_model.pkl", "wb") as f:
    pickle.dump(knn, f)

print("\n✅ Training complete! Saved: models/face_model.pkl")
import cv2
import numpy as np
import pickle
import sys
import os

from utils.trt_infer import TRTFaceNetInference
from utils.preprocess import HaarFaceDetector, crop_and_preprocess
print("DEBUG: Script started")
# Load models
engine = TRTFaceNetInference("models/facenet.trt")

with open("models/face_model.pkl", "rb") as f:
    knn = pickle.load(f)

detector = HaarFaceDetector("haarcascade_frontalface_default.xml")


def predict_identity(embedding, threshold=0.6):
    distances, _ = knn.kneighbors(embedding)
    min_dist = distances[0][0]
    label = knn.predict(embedding)[0] if min_dist <= threshold else "Unknown"
    return label, min_dist


# -------------------------
# GET IMAGE PATH
# -------------------------
if len(sys.argv) > 1:
    image_path = sys.argv[1]
else:
    print("Usage: python image_recognition.py <image_path>")
    sys.exit(0)

if not os.path.exists(image_path):
    print("Image not found:", image_path)
    sys.exit(1)

print("Loading image:", image_path)

# -------------------------
# PROCESS IMAGE
# -------------------------
image = cv2.imread(image_path)

if image is None:
    print("Failed to load image")
    sys.exit(1)

faces = detector.detect(image)

print(f"Detected {len(faces)} face(s)")

for (x, y, w, h) in faces:
    tensor = crop_and_preprocess(image, (x, y, w, h))
    embedding, _ = engine.get_inference_time_ms(tensor)

    label, dist = predict_identity(embedding)

    color = (0, 255, 0) if label != "Unknown" else (0, 0, 255)

    cv2.rectangle(image, (x, y), (x+w, y+h), color, 2)
    cv2.putText(image, f"{label} ({dist:.2f})", (x, y-10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

cv2.imshow("Result", image)
cv2.waitKey(0)
cv2.destroyAllWindows()
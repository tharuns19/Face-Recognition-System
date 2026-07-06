import cv2
import numpy as np

FACE_SIZE = 160
NORM_MEAN = 0.5
NORM_STD = 0.5


class HaarFaceDetector:
    def __init__(self, cascade_path: str):
        self.detector = cv2.CascadeClassifier(cascade_path)
        if self.detector.empty():
            raise FileNotFoundError(
                f"[Haar] Could not load cascade: {cascade_path}"
            )

    def detect(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.equalizeHist(gray)

        faces = self.detector.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(60, 60),
            flags=cv2.CASCADE_SCALE_IMAGE
        )

        if len(faces) == 0:
            return []
        return [tuple(f) for f in faces]


class MTCNNFaceDetector:
    def __init__(self):
        try:
            from mtcnn import MTCNN
            self._detector = MTCNN()
            self._available = True
            print("[MTCNN] Detector initialized.")
        except ImportError:
            self._available = False
            print("[MTCNN] Package not installed — falling back to Haarcascade.")

    @property
    def available(self):
        return self._available

    def detect(self, frame):
        if not self._available:
            return []

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self._detector.detect_faces(rgb)
        boxes = []
        for r in results:
            if r["confidence"] < 0.85:
                continue
            x, y, w, h = r["box"]
            x, y = max(0, x), max(0, y)
            boxes.append((x, y, w, h))
        return boxes


def crop_and_preprocess(frame, bbox, margin=20):
    """
    Crop face from frame, add margin, resize to 160x160,
    normalize to [-1, 1], return shape (1, 3, 160, 160).

    margin: extra pixels around the detected box so
            FaceNet sees the full face including forehead/chin.
    """
    x, y, w, h = bbox
    h_frame, w_frame = frame.shape[:2]

    # apply margin
    x1 = max(0, x - margin)
    y1 = max(0, y - margin)
    x2 = min(w_frame, x + w + margin)
    y2 = min(h_frame, y + h + margin)

    face_crop = frame[y1:y2, x1:x2]

    if face_crop.size == 0:
        raise ValueError("[Preprocess] Face crop is empty.")

    # BGR → RGB
    face_rgb = cv2.cvtColor(face_crop, cv2.COLOR_BGR2RGB)

    # resize to 160×160
    face_resized = cv2.resize(
        face_rgb, (FACE_SIZE, FACE_SIZE),
        interpolation=cv2.INTER_LINEAR
    )

    # normalize to [-1, 1]
    face_float = face_resized.astype(np.float32) / 255.0
    face_norm = (face_float - NORM_MEAN) / NORM_STD

    # HWC → CHW → batch dim → (1, 3, 160, 160)
    face_chw = np.transpose(face_norm, (2, 0, 1))
    face_batch = np.expand_dims(face_chw, axis=0)

    return np.ascontiguousarray(face_batch.astype(np.float32))
"""
Utility functions — image cropping, geometry helpers.

Performance notes:
  - Haar cascade is a module-level singleton (loaded once, not per-crop).
  - Filenames use uuid4 hex to avoid thread race conditions.
  - Duplicate suppression: only one crop saved per (tracker_id) session.
    Caller is responsible for not invoking crop_and_save_person twice for
    the same tracker_id — enforced via counted_ids in main.py.
"""
import cv2
import os
import uuid

from config import SAVED_FACES_DIR

# ─────────────────────────────────────────────
# Module-level singleton: load Haar cascade ONCE
# (not on every crop call — avoids repeated disk reads)
# ─────────────────────────────────────────────
_face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
)


def crop_and_save_person(frame, bbox, tracker_id, save_dir=SAVED_FACES_DIR):
    """
    Crop a detected person from the frame and save ONE face thumbnail to disk.

    Uses the module-level Haar cascade (not reloaded each call).
    Filename uses uuid4 hex to prevent thread race conditions when multiple
    background threads crop simultaneously.

    Returns the saved file path, or None on failure.
    """
    os.makedirs(save_dir, exist_ok=True)

    x1, y1, x2, y2 = map(int, bbox)
    h, w = frame.shape[:2]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, x2), min(h, y2)

    person_crop = frame[y1:y2, x1:x2]
    if person_crop.size == 0:
        return None

    # Detect face within the person crop using the singleton cascade
    gray = cv2.cvtColor(person_crop, cv2.COLOR_BGR2GRAY)
    faces = _face_cascade.detectMultiScale(
        gray, scaleFactor=1.1, minNeighbors=3, minSize=(20, 20)
    )

    if len(faces) > 0:
        # Extract the largest detected face
        (fx, fy, fw, fh) = max(faces, key=lambda b: b[2] * b[3])
        face_crop = person_crop[fy:fy + fh, fx:fx + fw]
    else:
        # Fallback: top 1/3 of bounding box (head/shoulders region)
        ph, pw = person_crop.shape[:2]
        face_crop = person_crop[0:max(1, int(ph / 3)), :]

    if face_crop.shape[0] == 0 or face_crop.shape[1] == 0:
        return None

    # Resize to a consistent thumbnail size for Excel embedding
    face_crop = cv2.resize(face_crop, (60, 60))

    # uuid4 hex ensures unique filenames across threads with zero collision risk
    unique_token = uuid.uuid4().hex
    filepath = os.path.join(save_dir, f'face_{tracker_id}_{unique_token}.jpg')
    cv2.imwrite(filepath, face_crop, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return filepath


def calculate_center(bbox):
    """Get center (cx, cy) of a bounding box [x1, y1, x2, y2]."""
    x1, y1, x2, y2 = bbox
    return ((x1 + x2) / 2, (y1 + y2) / 2)


def get_bbox_aspect_ratio(bbox):
    """Return width/height ratio of a bounding box."""
    x1, y1, x2, y2 = bbox
    w = x2 - x1
    h = y2 - y1
    return w / h if h > 0 else 0

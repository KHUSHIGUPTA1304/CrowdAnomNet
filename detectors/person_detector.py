"""
PersonDetector — clean wrapper around YOLOv8 for person-only detection.
"""
import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

from ultralytics import YOLO
import supervision as sv

from config import YOLO_MODEL, CONFIDENCE_THRESHOLD


class PersonDetector:
    """Loads YOLOv8 once and exposes a simple .detect(frame) API."""

    PERSON_CLASS_ID = 0  # COCO class 0 = person

    def __init__(self, model_path: str = YOLO_MODEL, confidence: float = CONFIDENCE_THRESHOLD):
        print(f"[PersonDetector] Loading YOLO model from {model_path} ...")
        self.model = YOLO(model_path)
        self.confidence = confidence

    def detect(self, frame) -> sv.Detections:
        """Run inference on a single frame; returns only *person* detections."""
        results = self.model(
            frame,
            classes=[self.PERSON_CLASS_ID],
            conf=self.confidence,
            verbose=False,
        )[0]
        return sv.Detections.from_ultralytics(results)

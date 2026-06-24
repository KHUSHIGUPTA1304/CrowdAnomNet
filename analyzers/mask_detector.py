"""
Mask Detector Analyzer
Uses a YOLO-based face mask model to classify cropped faces into Mask / No Mask.
"""
import os
import cv2
from ultralytics import YOLO

from config import MASK_MODEL_PATH

class MaskDetector:
    def __init__(self):
        if not os.path.exists(MASK_MODEL_PATH):
            raise FileNotFoundError(f"Mask model not found at {MASK_MODEL_PATH}. Please download it.")
        
        # Load the YOLO model
        self.model = YOLO(MASK_MODEL_PATH)
        print(f"[MaskDetector] Loaded model from {MASK_MODEL_PATH}")
        print(f"[MaskDetector] Classes: {self.model.names}")

    def analyze(self, image_path: str):
        """
        Runs the YOLO mask model on a cropped image.
        Returns (has_mask: bool, confidence: float) or (None, None) if undetermined.
        """
        if not image_path or not os.path.exists(image_path):
            return None, None

        img = cv2.imread(image_path)
        if img is None:
            return None, None

        # Run inference
        results = self.model(img, verbose=False)
        if not results or len(results) == 0:
            return None, None

        result = results[0]
        label = "unknown"
        conf = 0.0

        if hasattr(result, "probs") and result.probs is not None:
            # Classification model
            top1_idx = int(result.probs.top1)
            conf = float(result.probs.top1conf)
            label = result.names[top1_idx].lower()
            
        elif hasattr(result, "boxes") and result.boxes is not None and len(result.boxes) > 0:
            # Detection model (bounding box on face)
            best_box = max(result.boxes, key=lambda b: float(b.conf[0]))
            cls_idx = int(best_box.cls[0])
            conf = float(best_box.conf[0])
            label = result.names[cls_idx].lower()
        else:
            return None, None

        # Logic to determine mask presence based on common class names
        if "no" in label or "without" in label:
            has_mask = False
        elif "mask" in label or "with" in label:
            has_mask = True
        else:
            # Unknown label — return None so caller knows result is undetermined,
            # not a confirmed "no mask" reading.
            return None, conf

        return has_mask, conf

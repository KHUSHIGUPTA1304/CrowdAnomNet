"""
Action Recognizer — VideoMAE-based action/violence detection.

Disabled by default in config.py (action_recognition=False) because it
requires GPU + HuggingFace transformers. Flip FEATURES["action_recognition"]
to True only when running on a CUDA-capable machine.

Fix: frame_buffer uses collections.deque(maxlen=16) instead of a plain list
with pop(0). list.pop(0) is O(n) because it shifts every element; deque drops
the oldest element in O(1).
"""
import cv2
import torch
from collections import deque


class ActionRecognizer:
    def __init__(self):
        print("[ActionRecognizer] Initializing VideoMAE Model for Action/Violence Detection...")
        device = 0 if torch.cuda.is_available() else -1
        self.pipe = None
        try:
            from transformers import pipeline
            self.pipe = pipeline(
                "video-classification",
                model="MCG-NJU/videomae-base-finetuned-kinetics",
                device=device,
            )
            print("[ActionRecognizer] ✅ VideoMAE loaded.")
        except Exception as e:
            print(f"[ActionRecognizer] Initialization failed (missing torch or transformers?): {e}")

        # FIX: deque with maxlen=16 drops oldest frame automatically in O(1)
        # instead of list.pop(0) which is O(n) every frame
        self.buffer_size = 16
        self.frame_buffer = deque(maxlen=self.buffer_size)

        # Kinetics-400 labels mapped to our alert categories
        self.violence_labels = ['punching', 'fighting', 'wrestling', 'kicking', 'slapping', 'headbutting']
        self.anomaly_labels  = ['running', 'falling', 'climbing', 'tripping']

    def update(self, frame):
        """Buffer a single frame (resized to 224×224 RGB) for 3D CNN inference."""
        if self.pipe is None:
            return
        # VideoMAE expects RGB
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        rgb_frame = cv2.resize(rgb_frame, (224, 224))
        self.frame_buffer.append(rgb_frame)   # deque auto-drops oldest when full

    def analyze(self):
        """
        Run VideoMAE inference on the current 16-frame buffer.
        Returns: (action: str, confidence: float, is_violence: bool, is_anomaly: bool)
        """
        if self.pipe is None or len(self.frame_buffer) < self.buffer_size:
            return None, 0.0, False, False

        try:
            results = self.pipe(list(self.frame_buffer))
            top_result = results[0]
            action = top_result['label'].lower()
            conf   = top_result['score']

            is_violence = any(v in action for v in self.violence_labels)
            is_anomaly  = any(a in action for a in self.anomaly_labels)

            return action, conf, is_violence, is_anomaly
        except Exception as e:
            print(f"[ActionRecognizer] Inference error: {e}")
            return None, 0.0, False, False

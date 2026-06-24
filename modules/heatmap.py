"""
Heatmap Module — accumulates a density heatmap over time.
"""
import cv2
import numpy as np
import supervision as sv

from config import HEATMAP_SNAPSHOT_PATH


class HeatmapGenerator:
    """Uses supervision's HeatMapAnnotator and maintains a snapshot."""

    def __init__(self):
        self.annotator = sv.HeatMapAnnotator()

    def annotate(self, frame, detections: sv.Detections) -> np.ndarray:
        """Overlay the heatmap on the frame."""
        return self.annotator.annotate(scene=frame.copy(), detections=detections)

    def save_snapshot(self, heatmap_frame, cam_id=None):
        """Save the current heatmap frame as a JPEG for dashboard display."""
        path = HEATMAP_SNAPSHOT_PATH.replace('.jpg', f'_cam{cam_id}.jpg') if cam_id else HEATMAP_SNAPSHOT_PATH
        cv2.imwrite(path, heatmap_frame)

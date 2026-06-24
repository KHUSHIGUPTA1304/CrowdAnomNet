"""
Fall Detector — geometric heuristic based on bounding box aspect ratio.
No ML required. If a person's bbox becomes wider than tall for several
consecutive frames, it flags a potential fall.
"""
from collections import defaultdict

from config import FALL_ASPECT_RATIO_THRESHOLD, FALL_CONSECUTIVE_FRAMES


class FallDetector:
    """Detects falls by monitoring bounding box aspect ratio over time."""

    def __init__(
        self,
        ratio_threshold: float = FALL_ASPECT_RATIO_THRESHOLD,
        consecutive_frames: int = FALL_CONSECUTIVE_FRAMES,
    ):
        self.ratio_threshold = ratio_threshold
        self.consecutive_frames = consecutive_frames
        # {tracker_id: number_of_consecutive_horizontal_frames}
        self._horizontal_count = defaultdict(int)
        self.falls = []  # IDs flagged this frame

    def update(self, detections) -> list:
        """
        Check each tracked detection for a fall.
        Returns list of tracker_ids that are currently flagged as fallen.
        """
        self.falls = []

        if detections.tracker_id is None:
            return self.falls

        current_ids = set()

        for i, tid in enumerate(detections.tracker_id):
            tid = int(tid)
            current_ids.add(tid)
            x1, y1, x2, y2 = detections.xyxy[i]
            w = x2 - x1
            h = y2 - y1

            if h == 0:
                continue

            aspect_ratio = w / h

            if aspect_ratio > self.ratio_threshold:
                self._horizontal_count[tid] += 1
            else:
                self._horizontal_count[tid] = 0

            if self._horizontal_count[tid] >= self.consecutive_frames:
                self.falls.append(tid)

        # Clean up IDs no longer tracked
        stale = [k for k in self._horizontal_count if k not in current_ids]
        for k in stale:
            del self._horizontal_count[k]

        return self.falls

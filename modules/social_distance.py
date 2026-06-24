"""
Social Distance Checker — calculates pairwise distances and flags violations.
"""
import cv2
import numpy as np
from itertools import combinations

from config import SOCIAL_DISTANCE_MIN_PX, VIOLATION_COLOR


class SocialDistanceChecker:
    """Detects pairs of people standing too close together."""

    def __init__(self, min_distance_px: int = SOCIAL_DISTANCE_MIN_PX):
        self.min_distance = min_distance_px
        self.violations = []  # list of (id1, id2, dist) tuples each frame

    @staticmethod
    def _center(bbox):
        """Get center point of a bounding box [x1, y1, x2, y2]."""
        x1, y1, x2, y2 = bbox
        return ((x1 + x2) / 2, (y1 + y2) / 2)

    def check(self, detections) -> list:
        """
        Given tracked detections, find all pairs violating the distance threshold.
        Returns list of dicts: {"id1", "id2", "distance", "pt1", "pt2"}
        """
        self.violations = []

        if detections.tracker_id is None or len(detections.tracker_id) < 2:
            return self.violations

        ids = detections.tracker_id.tolist()
        bboxes = detections.xyxy
        centers = {tid: self._center(bboxes[i]) for i, tid in enumerate(ids)}

        for (id1, id2) in combinations(ids, 2):
            pt1 = centers[id1]
            pt2 = centers[id2]
            dist = np.sqrt((pt1[0] - pt2[0]) ** 2 + (pt1[1] - pt2[1]) ** 2)

            if dist < self.min_distance:
                self.violations.append({
                    "id1": id1,
                    "id2": id2,
                    "distance": round(dist, 1),
                    "pt1": (int(pt1[0]), int(pt1[1])),
                    "pt2": (int(pt2[0]), int(pt2[1])),
                })

        return self.violations

    def annotate(self, frame, violations=None):
        """Draw red lines between violating pairs."""
        violations = violations or self.violations
        for v in violations:
            cv2.line(frame, v["pt1"], v["pt2"], VIOLATION_COLOR, 2)
            mid_x = (v["pt1"][0] + v["pt2"][0]) // 2
            mid_y = (v["pt1"][1] + v["pt2"][1]) // 2
            cv2.putText(
                frame,
                f'{v["distance"]:.0f}px',
                (mid_x, mid_y - 5),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, VIOLATION_COLOR, 1,
            )
        return frame

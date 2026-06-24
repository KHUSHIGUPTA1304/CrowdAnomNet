"""
PeopleTracker — wrapper around supervision's ByteTrack.
"""
import supervision as sv

from config import LOST_TRACK_BUFFER


class PeopleTracker:
    """Wraps ByteTrack and exposes a simple .update(detections) API."""

    def __init__(self, lost_track_buffer: int = LOST_TRACK_BUFFER):
        self.tracker = sv.ByteTrack(lost_track_buffer=lost_track_buffer)

    def update(self, detections: sv.Detections) -> sv.Detections:
        """Feed raw detections in, get tracked detections (with .tracker_id) out."""
        return self.tracker.update_with_detections(detections)

    def reset(self):
        """Reset all internal state (useful between videos)."""
        self.tracker = sv.ByteTrack(lost_track_buffer=LOST_TRACK_BUFFER)

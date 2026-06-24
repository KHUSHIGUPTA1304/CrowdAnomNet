"""
Line Counter — IN / OUT crossing counter using supervision's LineZone.
=========================================================================
Draws a horizontal line across the frame at a configurable Y position.
Crossing from bottom of frame → top = IN (entering)
Crossing from top of frame → bottom = OUT (leaving)

Handles supervision API changes across versions gracefully.
"""
import cv2
import numpy as np
import supervision as sv

from config import LINE_CROSSING_Y_RATIO


class LineCounter:
    """Wraps sv.LineZone to count IN/OUT crossings."""

    def __init__(self, frame_width: int, frame_height: int, cam_id: int = 1):
        self.cam_id       = cam_id
        self.frame_width  = frame_width
        self.frame_height = frame_height

        # Crossing line at Y_RATIO of frame height
        y     = int(frame_height * LINE_CROSSING_Y_RATIO)
        start = sv.Point(0, y)
        end   = sv.Point(frame_width, y)

        self.line_zone = sv.LineZone(start=start, end=end)

        # Build annotator — handle supervision API differences across versions
        self.annotator = self._build_annotator()

        self._last_in  = 0
        self._last_out = 0

    def _build_annotator(self):
        """Try both old and new supervision LineZone annotator APIs."""
        try:
            return sv.LineZoneAnnotator(
                thickness=2,
                text_thickness=1,
                text_scale=0.5,
            )
        except Exception:
            pass
        try:
            return sv.LineZoneAnnotator()
        except Exception:
            return None   # Will fall back to manual drawing

    @property
    def total_in(self) -> int:
        return self.line_zone.in_count

    @property
    def total_out(self) -> int:
        return self.line_zone.out_count

    def update(self, detections: sv.Detections):
        """
        Feed detections, updates in/out counts.
        Returns (crossed_in: bool, crossed_out: bool) flags for this frame.
        """
        self.line_zone.trigger(detections=detections)

        new_in  = self.total_in  != self._last_in
        new_out = self.total_out != self._last_out
        self._last_in  = self.total_in
        self._last_out = self.total_out

        return new_in, new_out

    def annotate(self, frame: np.ndarray, detections: sv.Detections = None) -> np.ndarray:
        """Draw the crossing line and IN/OUT counts on the frame."""
        y_pos = int(self.frame_height * LINE_CROSSING_Y_RATIO)

        # Try supervision annotator first
        if self.annotator is not None:
            try:
                # supervision >= 0.18 uses line_counter kwarg
                frame = self.annotator.annotate(
                    frame=frame,
                    line_counter=self.line_zone,
                )
            except TypeError:
                try:
                    # older versions use line_zone
                    frame = self.annotator.annotate(
                        frame=frame,
                        line_zone=self.line_zone,
                    )
                except Exception:
                    # Fallback to manual drawing
                    self._draw_manual(frame, y_pos)
        else:
            self._draw_manual(frame, y_pos)

        # IN/OUT counter text overlay
        cv2.putText(
            frame,
            f"IN: {self.total_in}   OUT: {self.total_out}",
            (self.frame_width // 2 - 70, y_pos - 10),
            cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 229, 255), 2,
        )
        return frame

    def _draw_manual(self, frame: np.ndarray, y_pos: int):
        """Fallback: manually draw the crossing line."""
        cv2.line(frame, (0, y_pos), (self.frame_width, y_pos), (0, 229, 255), 2)
        cv2.putText(frame, "IN/OUT LINE",
                    (10, y_pos - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 229, 255), 1)

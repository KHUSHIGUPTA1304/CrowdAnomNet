"""
Zone Counter — polygon-based zone occupancy counting using supervision.
"""
import cv2
import numpy as np
import supervision as sv

from config import ZONES


class ZoneCounter:
    """Counts people inside defined polygon zones each frame."""

    def __init__(self, zones: list = None):
        self.zone_configs = zones or ZONES
        self.sv_zones = []
        self.zone_annotators = []
        self.counts = {}  # {zone_name: count}

        for z in self.zone_configs:
            polygon = z["polygon"]
            sv_zone = sv.PolygonZone(polygon=polygon)
            self.sv_zones.append(sv_zone)
            self.zone_annotators.append(
                sv.PolygonZoneAnnotator(
                    zone=sv_zone,
                    color=sv.Color.from_bgr_tuple(z.get("color", (0, 255, 0))),
                    thickness=2,
                    text_thickness=1,
                    text_scale=0.5,
                )
            )

    def update(self, detections: sv.Detections) -> dict:
        """
        Count detections in each zone.
        Returns dict: {zone_name: count}
        """
        self.counts = {}
        for i, (sv_zone, zone_cfg) in enumerate(zip(self.sv_zones, self.zone_configs)):
            mask = sv_zone.trigger(detections=detections)
            self.counts[zone_cfg["name"]] = int(mask.sum()) if mask is not None else 0
        return self.counts

    def annotate(self, frame) -> np.ndarray:
        """Draw zone polygons and counts on the frame."""
        for i, (annotator, zone_cfg) in enumerate(zip(self.zone_annotators, self.zone_configs)):
            frame = annotator.annotate(scene=frame)
            # Also draw the zone name
            polygon = zone_cfg["polygon"]
            centroid = polygon.mean(axis=0).astype(int)
            count = self.counts.get(zone_cfg["name"], 0)
            cv2.putText(
                frame,
                f'{zone_cfg["name"]}: {count}',
                (centroid[0] - 30, centroid[1] - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                zone_cfg.get("color", (0, 255, 0)), 2,
            )
        return frame

    def get_overflowing_zones(self) -> list:
        """Return zones where count exceeds max_capacity."""
        overflows = []
        for zone_cfg in self.zone_configs:
            name = zone_cfg["name"]
            max_cap = zone_cfg.get("max_capacity", float("inf"))
            count = self.counts.get(name, 0)
            if count > max_cap:
                overflows.append({"zone": name, "count": count, "max": max_cap})
        return overflows

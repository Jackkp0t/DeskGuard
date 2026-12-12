from math import dist, hypot, isfinite

from .roi import box_area, center, intersection
from .types import Detection, Track


class ObjectTracker:
    """One-to-one, class-aware association for a fixed tabletop camera."""

    def __init__(self, resolution, missing_grace_s=2.0, min_iou=0.12, max_center_distance=0.035):
        self.frame_diagonal = hypot(*resolution)
        self.missing_grace_s = missing_grace_s
        self.min_iou = min_iou
        self.max_center_distance = max_center_distance
        self.tracks: dict[int, Track] = {}
        self.next_id = 1
        self.previous_timestamp = -1.0

    def update(self, detections: list[Detection], timestamp_s: float) -> list[Track]:
        if not isfinite(timestamp_s) or timestamp_s < 0 or timestamp_s <= self.previous_timestamp:
            raise ValueError("Object tracker requires a strictly increasing video timestamp")
        self.previous_timestamp = timestamp_s
        active = {
            track_id: Track(track_id, track.detection, False, track.last_seen_s)
            for track_id, track in self.tracks.items()
            if timestamp_s - track.last_seen_s <= self.missing_grace_s
        }
        candidates = []
        for track in active.values():
            for index, detected in enumerate(detections):
                cost = self._cost(track.detection, detected)
                if cost is not None:
                    candidates.append((cost, track.track_id, index))

        claimed_tracks, claimed_detections = set(), set()
        for _, track_id, index in sorted(candidates):
            if track_id in claimed_tracks or index in claimed_detections:
                continue
            active[track_id] = Track(track_id, detections[index], True, timestamp_s)
            claimed_tracks.add(track_id)
            claimed_detections.add(index)

        for index, detected in enumerate(detections):
            if index not in claimed_detections:
                active[self.next_id] = Track(self.next_id, detected, True, timestamp_s)
                self.next_id += 1
        self.tracks = active
        return list(active.values())

    def _cost(self, first: Detection, second: Detection) -> float | None:
        if first.class_name != second.class_name:
            return None
        overlap = intersection(first.bbox, second.bbox)
        iou = overlap / (box_area(first.bbox) + box_area(second.bbox) - overlap)
        distance = dist(center(first.bbox), center(second.bbox)) / self.frame_diagonal
        if distance > 2 * self.max_center_distance or (iou < self.min_iou and distance > self.max_center_distance):
            return None
        return 0.65 * (1 - iou) + 0.35 * min(1.0, distance / self.max_center_distance)

from math import dist, hypot, isfinite, sqrt

from .evaluator import iou
from .roi import box_area, center
from .temporal import TemporalMemory
from .types import Detection, Track


SAME_CLASS_DUPLICATE_IOU = 0.60
CLASS_CONFLICT_IOU = 0.90


def _nearly_identical(first, second, min_iou):
    smaller, larger = sorted((box_area(first), box_area(second)))
    return (smaller > 0 and smaller >= 0.80 * larger
            and dist(center(first), center(second)) <= 0.20 * sqrt(smaller)
            and iou(first, second) >= min_iou)


def suppress_duplicate_detections(detections: list[Detection], history: list[Track]) -> list[Detection]:
    """Remove overlapping proposals before association without merging established neighbors."""
    if len(detections) < 2:
        return detections

    def anchor(det):
        options = [(iou(det.bbox, t.detection.bbox), t) for t in history
                   if t.detection.class_name == det.class_name]
        overlap, track = max(options, key=lambda item: item[0], default=(0, None))
        return track if overlap >= 0.60 else None

    anchors = [anchor(det) for det in detections]
    kept = []
    for i in sorted(range(len(detections)), key=lambda index: -detections[index].confidence):
        box = detections[i]
        for j in kept:
            other = detections[j]
            if (box.class_name != other.class_name
                    or not _nearly_identical(box.bbox, other.bbox, SAME_CLASS_DUPLICATE_IOU)):
                continue
            first, second = anchors[i], anchors[j]
            if (first is not None and second is not None and first.track_id != second.track_id
                    and not _nearly_identical(first.detection.bbox, second.detection.bbox, SAME_CLASS_DUPLICATE_IOU)):
                continue
            break
        else:
            kept.append(i)

    keep = []
    for i in sorted(kept):
        box = detections[i]
        # Resolve the known book/pencil conflict only with a recent matching track and
        # comparable confidence. Ambiguous classes and nested objects remain observable.
        conflicts = anchors[i] is None and any(
            anchors[j] is not None and {box.class_name, detections[j].class_name} == {"book", "pencil_case"}
            and _nearly_identical(box.bbox, detections[j].bbox, CLASS_CONFLICT_IOU)
            and box.confidence <= detections[j].confidence + 0.12
            for j in kept
        )
        if not conflicts:
            keep.append(box)
    return keep


class ObjectTracker:
    """One-to-one, class-aware association for a fixed tabletop camera."""

    def __init__(self, resolution, missing_grace_s=2.0, min_iou=0.12, max_center_distance=0.035,
                 duplicate_filter=False, dormant_s=0.0, class_fusion=False, on_table=None):
        self.frame_diagonal = hypot(*resolution)
        self.missing_grace_s = missing_grace_s
        self.min_iou = min_iou
        self.max_center_distance = max_center_distance
        self.duplicate_filter = duplicate_filter
        self.tracks: dict[int, Track] = {}
        self.next_id = 1
        self.previous_timestamp = -1.0
        self.memory = (TemporalMemory(missing_grace_s, dormant_s, class_fusion, on_table)
                       if dormant_s or class_fusion else None)

    def update(self, detections: list[Detection], timestamp_s: float, *, frame=None) -> list[Track]:
        if not isfinite(timestamp_s) or timestamp_s < 0 or timestamp_s <= self.previous_timestamp:
            raise ValueError("Object tracker requires a strictly increasing video timestamp")
        self.previous_timestamp = timestamp_s
        if self.duplicate_filter:
            history = [t for t in self.tracks.values()
                       if t.observed and timestamp_s - t.last_seen_s <= min(0.5, self.missing_grace_s)]
            detections = suppress_duplicate_detections(detections, history)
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

        matched, claimed_detections = {}, set()
        for _, track_id, index in sorted(candidates):
            if track_id in matched or index in claimed_detections:
                continue
            matched[track_id] = index
            claimed_detections.add(index)

        appearances, recovered = {}, {}
        if self.memory is not None:
            appearances = self.memory.describe(frame, detections)
            recovered = self.memory.link(active, detections, appearances, matched, timestamp_s)
            matched.update(recovered)
            claimed_detections.update(matched.values())

        for index in range(len(detections)):
            if index not in claimed_detections:
                matched[self.next_id] = index
                self.next_id += 1
        for track_id, index in matched.items():
            detected = detections[index]
            active[track_id] = (self.memory.observe(track_id, detected, timestamp_s, appearances.get(index),
                                                   recovered=track_id in recovered)
                                if self.memory is not None else Track(track_id, detected, True, timestamp_s))
        if self.memory is not None:
            self.memory.expire(timestamp_s)
        self.tracks = active
        return list(active.values())

    def _cost(self, first: Detection, second: Detection) -> float | None:
        if first.class_name != second.class_name:
            return None
        overlap = iou(first.bbox, second.bbox)
        distance = dist(center(first.bbox), center(second.bbox)) / self.frame_diagonal
        if distance > 2 * self.max_center_distance or (overlap < self.min_iou and distance > self.max_center_distance):
            return None
        return 0.65 * (1 - overlap) + 0.35 * min(1.0, distance / self.max_center_distance)

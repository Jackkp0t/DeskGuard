"""Optional appearance recovery and evidence-based category stabilization."""

from collections import Counter, deque
from dataclasses import dataclass
from math import dist, sqrt

import cv2
import numpy as np

from .evaluator import iou
from .roi import box_area, center
from .types import Detection, TemporalObservation, Track


CONFUSABLE = {"book", "pencil_case"}
HISTOGRAM_DISTANCE = 0.28
APPEARANCE_MATCH_IOU = 0.50
CATEGORY_LINK_IOU = 0.75
VOTE_WINDOW = 5
VOTE_MARGIN = 0.25


def _near(first, second, overlap_min, area_ratio=.70):
    smaller, larger = sorted((box_area(first), box_area(second)))
    return (smaller > 0 and smaller >= area_ratio * larger
            and dist(center(first), center(second)) <= .30 * sqrt(smaller)
            and iou(first, second) >= overlap_min)


def _appearance(frame, box):
    height, width = frame.shape[:2]
    left, top, right, bottom = map(round, box)
    dx, dy = (right - left) // 10, (bottom - top) // 10
    x1, y1 = max(0, left + dx), max(0, top + dy)
    x2, y2 = min(width, right - dx), min(height, bottom - dy)
    if x2 <= x1 or y2 <= y1:
        return None
    patch = frame[y1:y2, x1:x2]
    if not patch.size:
        return None
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1, 2], None, [12, 8, 8], [0, 180, 0, 256, 0, 256])
    return cv2.normalize(hist, None, norm_type=cv2.NORM_L1).ravel()


def _unique_pairs(pairs):
    tracks = Counter(track for track, _ in pairs)
    detections = Counter(index for _, index in pairs)
    return {track: index for track, index in pairs if tracks[track] == detections[index] == 1}


@dataclass
class _Memory:
    track: Track
    prototype: np.ndarray | None
    on_table: bool
    votes: deque


class TemporalMemory:
    def __init__(self, missing_grace_s, dormant_s, class_fusion, on_table):
        if dormant_s and (dormant_s <= missing_grace_s or on_table is None):
            raise ValueError("Dormant recovery requires a longer age limit and a table region")
        self.grace = missing_grace_s
        self.dormant_s = dormant_s
        self.class_fusion = class_fusion
        self.on_table = on_table
        self.memory: dict[int, _Memory] = {}

    def describe(self, frame, detections):
        if not self.dormant_s:
            return {}
        if frame is None:
            raise ValueError("Dormant recovery needs the source frame for appearance matching")
        return {i: _appearance(frame, det.bbox)
                for i, det in enumerate(detections) if self.on_table(det)}

    def link(self, active, candidates, observations, matched, timestamp):
        remaining = set(range(len(candidates))) - set(matched.values())
        if self.class_fusion:
            cross = [(tid, i) for tid, track in active.items() if tid not in matched for i in remaining
                     if {track.detection.class_name, candidates[i].class_name} == CONFUSABLE
                     and _near(track.detection.bbox, candidates[i].bbox, CATEGORY_LINK_IOU, .80)]
            paired = _unique_pairs(cross)
            matched.update(paired)
            remaining.difference_update(paired.values())

        if not self.dormant_s:
            return {}
        dormant_matches = []
        for tid, memory in self.memory.items():
            old = memory.track.detection
            age = timestamp - memory.track.last_seen_s
            if tid in active or not memory.on_table or memory.prototype is None or not self.grace < age <= self.dormant_s:
                continue
            for i in remaining:
                appearance = observations.get(i)
                if (appearance is not None and candidates[i].class_name == old.class_name
                        and _near(old.bbox, candidates[i].bbox, APPEARANCE_MATCH_IOU)
                        and cv2.compareHist(memory.prototype, appearance, cv2.HISTCMP_BHATTACHARYYA)
                        <= HISTOGRAM_DISTANCE):
                    dormant_matches.append((tid, i))
        return _unique_pairs(dormant_matches)

    def observe(self, tid, detection, timestamp, appearance, recovered=False):
        before = self.memory.get(tid)
        votes = before.votes if before is not None else deque(maxlen=VOTE_WINDOW)
        if self.class_fusion and detection.class_name in CONFUSABLE:
            votes.append((detection.class_name, detection.confidence))
            label = before.track.detection.class_name if before is not None else detection.class_name
            scores = {cls: sum(conf for vote, conf in votes if vote == cls) for cls in CONFUSABLE}
            alternate = next(cls for cls in CONFUSABLE if cls != label)
            if (not any(vote == label for vote, _ in votes)
                    or (sum(vote == alternate for vote, _ in votes) >= 2
                        and scores[alternate] - scores[label] >= VOTE_MARGIN)):
                label = alternate
            if label != detection.class_name:
                confidence = max(conf for vote, conf in votes if vote == label)
                detection = Detection(label, detection.bbox, confidence)

        table = bool(self.dormant_s and self.on_table(detection))
        # Clear appearance memory as soon as the object is actually seen outside the table.
        prototype = appearance if table else None
        if table and before is not None and before.prototype is not None and appearance is not None:
            prototype = before.prototype * .65 + appearance * .35
        track = TemporalObservation(tid, detection, True, timestamp, recovered, self.class_fusion)
        self.memory[tid] = _Memory(track, prototype, table, votes)
        return track

    def expire(self, timestamp):
        for tid, memory in list(self.memory.items()):
            horizon = self.dormant_s if memory.on_table and memory.prototype is not None else self.grace
            if timestamp - memory.track.last_seen_s > horizon:
                del self.memory[tid]

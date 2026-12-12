"""Rank observed placement candidates using only evidence up to placement."""

from collections import defaultdict
from dataclasses import dataclass
from math import hypot
from typing import TYPE_CHECKING, Iterable

from .types import Box, PersonTrack

if TYPE_CHECKING:
    from .event_engine import EventConfig


@dataclass(frozen=True)
class CandidateScore:
    track_id: int
    last_inside_s: float
    activity_s: float | None
    space: float
    time: float | None
    motion: float | None
    score: float


def _distance(point: tuple[float, float], box: Box) -> float:
    x, y = point
    return hypot(max(box[0] - x, 0, x - box[2]), max(box[1] - y, 0, y - box[3]))


def rank_candidates(history: Iterable[tuple[float, dict[int, PersonTrack]]],
                    point: tuple[float, float], place_s: float, diagonal: float,
                    config: "EventConfig") -> tuple[CandidateScore, ...]:
    samples: dict[int, list[tuple[float, float]]] = defaultdict(list)
    for ts, people in history:
        if place_s - config.lookback_s <= ts <= place_s:
            for pid, person in people.items():
                if person.observed and person.in_activity_roi:
                    samples[pid].append((ts, _distance(point, person.detection.bbox)))

    scale = diagonal * config.distance_fraction
    approach = diagonal * config.approach_fraction
    ranked = []
    for pid, points in samples.items():
        space = max(0.0, 1 - min(d for _, d in points) / scale)
        start = points[0][1]
        last_s, end = points[-1]
        # Accumulate gradual approaches. Reset after each significant advance
        # so standing still near the object cannot refresh the activity time.
        peak = start
        activity_s = None
        for ts, distance in points[1:]:
            peak = max(peak, distance)
            if distance <= scale / 2 and peak - distance >= approach:
                activity_s = ts
                peak = distance
        time = motion = None
        if activity_s is not None:
            time = max(0.0, 1 - (place_s - activity_s) / config.lookback_s)
        if len(points) >= 2:
            motion = min(1.0, max(0.0, (start - end) / (diagonal * config.motion_fraction)))

        # Preserve the P3 spatial rule for one candidate, including seated placers.
        score = space
        if len(samples) > 1:
            score = (config.space_weight * space + config.time_weight * (time or 0.0)
                     + config.motion_weight * (motion or 0.0))
        ranked.append(CandidateScore(pid, last_s, activity_s, space, time, motion, score))
    return tuple(sorted(ranked, key=lambda c: (-c.score, c.track_id)))

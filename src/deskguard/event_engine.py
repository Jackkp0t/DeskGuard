"""Placement and unattended-object events on video time."""

from collections import deque
from dataclasses import dataclass
from math import dist, hypot, isclose, isfinite
from typing import Callable

from .association import CandidateScore, rank_candidates
from .types import Box, Detection, FrameRecord, PersonTrack, Track


@dataclass(frozen=True)
class EventConfig:
    initial_window_s: float = 3.0
    stable_placement_s: float = 0.5
    leave_confirm_s: float = 1.0
    alert_wait_s: float = 5.0
    lookback_s: float = 3.0
    missing_grace_s: float = 2.0
    removal_confirm_s: float = 0.25
    stable_radius_fraction: float = 0.012
    distance_fraction: float = 0.25
    edge_band_fraction: float = 0.01
    outward_travel_fraction: float = 0.03
    min_score: float = 0.50
    min_margin: float = 0.10
    approach_fraction: float = 0.025
    motion_fraction: float = 0.10
    space_weight: float = 0.40
    time_weight: float = 0.35
    motion_weight: float = 0.25

    def __post_init__(self):
        if any(not isfinite(v) or v <= 0 for v in vars(self).values()):
            raise ValueError("Event thresholds must be positive and finite")
        if not isclose(self.space_weight + self.time_weight + self.motion_weight, 1.0):
            raise ValueError("Association weights must sum to 1")
        if max(self.stable_radius_fraction, self.distance_fraction, self.min_score,
               self.min_margin, self.approach_fraction, self.motion_fraction,
               self.edge_band_fraction, self.outward_travel_fraction) > 1:
            raise ValueError("Fractions and score thresholds must be at most 1")
        if self.leave_confirm_s > self.alert_wait_s:
            raise ValueError("Confirmation cannot exceed the alert window")


@dataclass(frozen=True)
class Alert:
    video_id: str
    object_track_id: int
    episode_id: int
    class_name: str
    placer_track_id: int
    place_s: float
    leave_s: float
    alert_s: float
    bbox: Box
    association_score: float
    method: str = "ours"


@dataclass
class Episode:
    object_track_id: int
    episode_id: int
    class_name: str
    first_s: float
    last_seen_s: float
    state: str = "NEW"
    place_s: float | None = None
    placer_track_id: int | None = None
    association_score: float | None = None
    score_margin: float | None = None
    candidates: tuple[CandidateScore, ...] = ()
    association_reason: str | None = None
    leave_s: float | None = None
    alert_s: float | None = None
    removed_s: float | None = None
    reason: str = "stabilizing"
    anchor: tuple[float, float] | None = None
    stable_since: float | None = None
    off_table_since: float | None = None
    outside_since: float | None = None
    outside_x: float | None = None
    exiting_edge: bool = False
    last_inside_s: float | None = None
    state_before_occlusion: str | None = None

    @property
    def outcome(self) -> str:
        if self.alert_s is not None:
            return "alerted"
        if self.state == "REMOVED":
            return "removed"
        if self.state == "PREEXISTING":
            return "excluded"
        if self.state == "ATTENDED" and self.outside_since is None and self.reason == "in_activity":
            return "attended"
        return "undetermined"


def _center(box: Box) -> tuple[float, float]:
    return (box[0] + box[2]) / 2, (box[1] + box[3]) / 2


class EventEngine:
    def __init__(self, resolution: tuple[int, int], on_table: Callable[[Detection], bool],
                 config: EventConfig = EventConfig()):
        self.config = config
        self.on_table = on_table
        self.width = resolution[0]
        self.diagonal = hypot(*resolution)
        self._reset("")

    def _reset(self, video_id: str):
        self.video_id = video_id
        self.timestamp = -1.0
        self.episodes: dict[int, Episode] = {}
        self.completed: list[Episode] = []
        self.history: deque[tuple[float, dict[int, PersonTrack]]] = deque()

    def update(self, frame: FrameRecord) -> list[Alert]:
        if self.video_id != frame.video_id:
            self._reset(frame.video_id)
        t = frame.timestamp_s
        if not isfinite(t) or t < 0 or t <= self.timestamp:
            raise ValueError("Expected strictly increasing nonnegative video timestamps")
        self.timestamp = t
        people = {p.track_id: p for p in frame.persons if p.observed}
        self.history.append((t, people))
        # Confirmation may fall between frames. Keep the full window for each
        # placement still stabilizing, even with irregular sampling.
        earliest = min((e.stable_since for e in self.episodes.values()
                        if e.state == "NEW" and e.stable_since is not None), default=t)
        while self.history[0][0] < earliest - self.config.lookback_s:
            self.history.popleft()

        observed = {o.track_id: o for o in frame.objects if o.observed}
        for oid, obj in observed.items():
            prev = self.episodes.get(oid)
            if (prev is None or prev.state == "REMOVED") and self.on_table(obj.detection):
                if prev:
                    self.completed.append(prev)
                self.episodes[oid] = Episode(oid, prev.episode_id + 1 if prev else 1,
                                             obj.detection.class_name, t, t)
            elif (prev is not None and prev.state == "MISSING"
                  and getattr(obj, "recovered_from_occlusion", False) and self.on_table(obj.detection)):
                prev.state = prev.state_before_occlusion or "UNKNOWN"
                prev.state_before_occlusion = None
                prev.reason = "appearance_recovered"
        alerts = []
        for oid, item in self.episodes.items():
            if item.state == "REMOVED":
                continue
            obj = observed.get(oid)
            visible = False
            if item.state != "MISSING":
                if obj and getattr(obj, "fused_category", False) and item.alert_s is None:
                    item.class_name = obj.detection.class_name
                visible = self._presence(item, obj, t)
            if item.state == "MISSING":
                self._track_missing_placer(item, people.get(item.placer_track_id), t)
            elif item.state == "NEW" and visible:
                self._placement(item, obj, t)
            elif item.state in ("ATTENDED", "PENDING") or (
                    item.state == "UNKNOWN" and item.placer_track_id is not None):
                self._departure(item, people.get(item.placer_track_id), t)

            # A retained box, a possible removal or a return can never trigger an alert.
            if (item.state == "PENDING" and visible
                    and t >= item.leave_s + self.config.alert_wait_s):
                item.state, item.reason, item.alert_s = "ALERT", "observed_at_deadline", t
                alerts.append(Alert(self.video_id, oid, item.episode_id, item.class_name,
                                    item.placer_track_id, item.place_s, item.leave_s, t,
                                    obj.detection.bbox, item.association_score))
        return alerts

    def _track_missing_placer(self, item: Episode, person: PersonTrack | None, t: float):
        # A missing object blocks alerts, but the placer can still return or leave again.
        if item.placer_track_id is None or item.state_before_occlusion not in ("ATTENDED", "PENDING", "UNKNOWN"):
            return
        item.state = item.state_before_occlusion
        self._departure(item, person, t)
        item.state_before_occlusion = item.state
        item.state, item.reason = "MISSING", "lost_track"

    def _presence(self, item: Episode, obj: Track | None, t: float) -> bool:
        if obj is None:
            item.off_table_since = item.stable_since = None
            if t - item.last_seen_s > self.config.missing_grace_s:
                item.state_before_occlusion = item.state
                item.state, item.reason = "MISSING", "lost_track"
            return False
        item.last_seen_s = t
        if self.on_table(obj.detection):
            item.off_table_since = None
            return True
        item.stable_since = None
        if item.off_table_since is None:
            item.off_table_since = t
        elif t >= item.off_table_since + self.config.removal_confirm_s:
            item.state, item.reason, item.removed_s = "REMOVED", "observed_off_table", t
        return False

    def _placement(self, item: Episode, obj: Track, t: float):
        point = _center(obj.detection.bbox)
        # Compare to a fixed anchor so a slowly moving object cannot accumulate stability.
        if (item.stable_since is None
                or dist(point, item.anchor) > self.config.stable_radius_fraction * self.diagonal):
            item.anchor, item.stable_since = point, t
            return
        if t < item.stable_since + self.config.stable_placement_s:
            return
        if item.first_s < self.config.initial_window_s:
            item.state, item.reason = "PREEXISTING", "initial_window"
            return

        item.place_s = item.stable_since
        item.candidates = rank_candidates(self.history, item.anchor, item.place_s,
                                          self.diagonal, self.config)
        if not item.candidates:
            item.state = "UNKNOWN"
            item.reason = item.association_reason = "no_candidate"
            return
        best = item.candidates[0]
        item.association_score = best.score
        if len(item.candidates) > 1:
            item.score_margin = best.score - item.candidates[1].score
        if best.score < self.config.min_score:
            item.association_reason = "too_far" if len(item.candidates) == 1 else "low_score"
        elif item.score_margin is not None and item.score_margin < self.config.min_margin:
            item.association_reason = "ambiguous"
        if item.association_reason:
            item.state, item.reason = "UNKNOWN", item.association_reason
            return
        item.association_reason = "single" if len(item.candidates) == 1 else "ranked"
        pid, item.last_inside_s = best.track_id, best.last_inside_s
        item.state, item.placer_track_id = "ATTENDED", pid
        # Do not lose an exit during stabilization or backdate it before placement.
        for ts, people in self.history:
            if ts >= item.place_s:
                self._departure(item, people.get(pid), ts)

    def _departure(self, item: Episode, person: PersonTrack | None, t: float):
        if person and person.in_activity_roi:
            item.outside_since = item.leave_s = item.outside_x = None
            item.exiting_edge = False
            item.state, item.reason, item.last_inside_s = "ATTENDED", "in_activity", t
            return
        if item.state in ("PENDING", "UNKNOWN"):
            return
        if person:
            box = person.detection.bbox
            x = _center(box)[0]
            if item.outside_since is None:
                item.outside_since, item.outside_x = t, x
            # A fast exit may leave the image before the confirmation window ends.
            # Require observed outward travel after crossing AND contact with that edge.
            dx = (x - item.outside_x) / self.width
            band = self.config.edge_band_fraction * self.width
            travel = self.config.outward_travel_fraction
            item.exiting_edge = ((dx <= -travel and box[0] <= band)
                                 or (dx >= travel and box[2] >= self.width - band))
            item.reason = "confirming_exit"
        elif not item.exiting_edge:
            item.outside_since = item.outside_x = None
            item.reason = "placer_unobserved"
            if t - item.last_inside_s > self.config.missing_grace_s:
                item.state, item.reason = "UNKNOWN", "placer_lost"
            return
        if t >= item.outside_since + self.config.leave_confirm_s:
            item.state, item.leave_s = "PENDING", item.outside_since
            item.reason = "visible_exit" if person else "edge_exit"

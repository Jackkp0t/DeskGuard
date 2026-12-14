"""One shared placement lifecycle, three independent alert decisions."""

from dataclasses import asdict
from math import dist
from typing import Callable

from .event_engine import EventEngine
from .roi import center
from .types import Box, FrameRecord

METHODS = ("static", "empty", "ours")


class Comparison:
    def __init__(self, engine: EventEngine, in_activity: Callable[[Box], bool]):
        self.engine = engine
        self.in_activity = in_activity
        self.empty_since: float | None = None
        self.stationary: dict[tuple[int, int], tuple[tuple[float, float], float]] = {}
        self.fired: set[tuple[int, int, str]] = set()

    def update(self, frame: FrameRecord) -> list[dict]:
        if frame.video_id != self.engine.video_id:
            self.empty_since = None
            self.stationary.clear()
            self.fired.clear()
        ours = self.engine.update(frame)
        t = frame.timestamp_s
        occupied = (any(p.observed and p.in_activity_roi for p in frame.persons)
                    or any(self.in_activity(p.bbox) for p in frame.untracked_persons))
        if occupied:
            self.empty_since = None
        elif self.empty_since is None:
            self.empty_since = t

        alerts = []
        config = self.engine.config
        for obj in frame.objects:
            item = self.engine.episodes.get(obj.track_id)
            # place_s is shared even if association failed. Do not gate baselines
            # on the placer's ID or on whether "ours" has already alerted.
            if (not item or item.place_s is None or item.state in ("REMOVED", "MISSING")
                    or not obj.observed or not self.engine.on_table(obj.detection)):
                continue
            key = obj.track_id, item.episode_id
            anchor, start = self.stationary.get(key, (item.anchor, item.place_s))
            point = center(obj.detection.bbox)
            if dist(anchor, point) > config.stable_radius_fraction * self.engine.diagonal:
                anchor, start = point, t
            self.stationary[key] = anchor, start
            timers = {"static": start}
            if self.empty_since is not None:
                timers["empty"] = max(item.place_s, self.empty_since)
            for method, since in timers.items():
                token = (*key, method)
                if token in self.fired or t < since + config.alert_wait_s:
                    continue
                self.fired.add(token)
                # An earlier placer alert freezes its own label, not the other rules' observations.
                alerts.append(dict(video_id=frame.video_id, object_track_id=obj.track_id,
                                   episode_id=item.episode_id, class_name=obj.detection.class_name,
                                   place_s=item.place_s, timer_start_s=since, alert_s=t,
                                   bbox=obj.detection.bbox, method=method))
        return alerts + [asdict(a) for a in ours]

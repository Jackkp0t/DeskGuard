"""Match independent reference boxes once, then score each method's alert stream."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from math import isclose, isfinite
from statistics import mean, median

from .evaluator import iou, metrics
from .types import Box


@dataclass(frozen=True)
class Reference:
    video_id: str
    object_id: str
    episode_id: int
    class_name: str
    frame_id: int
    bbox: Box
    positive: bool | None
    leave_s: float | None
    expected_s: float | None

    @property
    def key(self):
        return self.video_id, self.object_id, self.episode_id


def reference_from_rows(event, box, last_s: float, wait: float) -> Reference:
    def seconds(name):
        raw = event.get(name)
        if not raw:
            return None
        t = float(raw)
        if not isfinite(t) or t < 0:
            raise ValueError(f"Invalid {name}")
        return t

    leave, expected = seconds("leave_time"), seconds("expected_alert_time")
    place, returned, removed = seconds("place_time"), seconds("return_time"), seconds("remove_time")
    if (event["preexisting"] not in ("0", "1") or not event["class_name"]
            or any(t is not None and t > last_s for t in (place, leave, returned, removed))
            or (place is not None and leave is not None and leave < place)
            or (returned is not None and (leave is None or returned < leave))):
        raise ValueError("Invalid event flags, timestamps or ordering")
    end = leave + wait if leave is not None else None
    action = [t for t in (returned, removed) if t is not None]
    cancelled = end is not None and any(t <= min(end, last_s) for t in action)
    existing = event["preexisting"] == "1"
    flag = event["should_alert"]
    if flag == "1" and (existing or cancelled or end is None or expected is None
                        or not isclose(expected, end, abs_tol=.001)):
        raise ValueError("Positive label contradicts placement, cancellation or frozen wait")
    if flag not in ("0", "1", "", "undetermined"):
        raise ValueError("Invalid should_alert")
    if not existing and not cancelled and end is not None and last_s < end:
        positive = None
    elif flag in ("0", "1"):
        positive = flag == "1"
    else:
        raise ValueError("Missing or invalid should_alert")
    coords = tuple(float(box[k]) for k in ("x1", "y1", "x2", "y2"))
    if not (all(isfinite(v) for v in coords) and 0 <= coords[0] < coords[2] and 0 <= coords[1] < coords[3]):
        raise ValueError("Invalid reference rectangle")
    return Reference(event["video_id"], event["object_id"], int(event.get("episode_id") or 1),
                     event["class_name"], int(box["reference_frame_id"]), coords, positive, leave, expected)


def model_key(row):
    return row["video_id"], row["object_track_id"], row["episode_id"]


def map_episodes(refs, observations, reference_iou: float):
    """Greedy highest IoU first across reference frames, never reuse either episode."""
    if not 0 < reference_iou <= 1:
        raise ValueError("Invalid reference IoU")
    index = defaultdict(list)
    for ref in refs:
        index[ref.video_id, ref.frame_id, ref.class_name].append(ref)
    pairs = []
    for row in observations:
        for ref in index.get((row["video_id"], row["frame_id"], row["class_name"]), ()):
            overlap = iou(ref.bbox, row["bbox"])
            if overlap >= reference_iou:
                pairs.append((-overlap, model_key(row), ref.key))
    mapping, used = {}, set()
    for negative_iou, track, human in sorted(pairs):
        if track not in mapping and human not in used:
            mapping[track] = human, -negative_iou
            used.add(human)
    return mapping


def evaluate(method, refs, mapping, alerts, early_s: float, late_s: float):
    if any(not isfinite(v) or v < 0 for v in (early_s, late_s)):
        raise ValueError("Invalid timing tolerance")
    lookup = {r.key: r for r in refs}
    if len(lookup) != len(refs):
        raise ValueError("Duplicate reference episode")
    hits, details, delays = set(), [], []

    def record(status, reason, ref, pred=None, overlap=None, delay=None):
        details.append(dict(method=method, video_id=ref.video_id if ref else pred["video_id"],
                            object_id=ref.object_id if ref else None, episode_id=ref.episode_id if ref else None,
                            track_id=pred["object_track_id"] if pred else None,
                            track_episode=pred["episode_id"] if pred else None, iou=overlap,
                            expected_s=ref.expected_s if ref else None, alert_s=pred["alert_s"] if pred else None,
                            status=status, reason=reason, delay_s=delay))

    for pred in sorted((a for a in alerts if a["method"] == method), key=lambda a: a["alert_s"]):
        key, overlap = mapping.get(model_key(pred), (None, None))
        ref = lookup.get(key)
        t = pred["alert_s"]
        if not isfinite(t) or t < 0:
            raise ValueError("Invalid alert time")
        if ref is None or pred["class_name"] != ref.class_name:
            reason = "unmatched"
        elif ref.positive is None:
            record("excluded", "truncated_alert", ref, pred, overlap)
            continue
        elif not ref.positive:
            reason = "negative"
        elif t < ref.expected_s - early_s:
            reason = "early"
        elif t > ref.expected_s + late_s:
            reason = "late"
        elif key in hits:
            reason = "duplicate"
        else:
            hits.add(key)
            delays.append(t - ref.leave_s)
            record("TP", "matched", ref, pred, overlap, delays[-1])
            continue
        record("FP", reason, ref, pred, overlap)
    for ref in refs:
        if ref.positive and ref.key not in hits:
            record("FN", "missed", ref)
        elif ref.positive is None:
            record("excluded", "truncated", ref)
    counts = Counter(r["status"] for r in details)
    tp, fp, fn = counts["TP"], counts["FP"], counts["FN"]
    precision, recall, f1 = metrics(tp, fp, fn)
    return dict(method=method, tp=tp, fp=fp, fn=fn, precision=precision, recall=recall, f1=f1,
                undetermined=sum(r.positive is None for r in refs),
                mean_delay_s=mean(delays) if delays else None,
                median_delay_s=median(delays) if delays else None), details

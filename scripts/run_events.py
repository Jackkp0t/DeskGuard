"""Replay a verified P2 cache with single- or multi-candidate placement association."""

import argparse
from contextlib import ExitStack
from dataclasses import asdict, replace
import hashlib
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2

from run_perception import ROOT, Regions, annotate, sha256
from deskguard.event_engine import EventConfig, EventEngine
from deskguard.types import Detection, FrameRecord, PersonTrack, RejectedPerson, TemporalObservation, Track


def detection(row):
    return Detection(row["class_name"], tuple(row["bbox"]), row["confidence"])


def read_record(line: str) -> FrameRecord:
    row = json.loads(line)
    row["persons"] = [PersonTrack(**{**obj, "detection": detection(obj["detection"])}) for obj in row["persons"]]
    row["objects"] = [
        (TemporalObservation if "recovered_from_occlusion" in obj or "fused_category" in obj else Track)(
            **{**obj, "detection": detection(obj["detection"])}) for obj in row["objects"]
    ]
    row["rejected_persons"] = [RejectedPerson(detection(obj["detection"]), obj["reason"])
                               for obj in row.get("rejected_persons", [])]
    row["untracked_persons"] = [detection(d) for d in row.get("untracked_persons", [])]
    return FrameRecord(**row)


def render(frame, regions, record, engine):
    # Reuse the P2 geometry and person IDs. Draw only current object boxes.
    annotate(frame, regions, replace(record, objects=[]))
    if engine.config.alert_wait_s != EventConfig.alert_wait_s:
        caption = f"DEV REPLAY  |  wait {engine.config.alert_wait_s:g}s"
        cv2.rectangle(frame, (0, 38), (345, 75), (24, 24, 24), -1)
        cv2.putText(frame, caption, (10, 64), 0, 0.68, (30, 194, 255), 2, cv2.LINE_AA)
    tracks = {obj.track_id: obj for obj in record.objects}
    rows = []
    for oid, item in engine.episodes.items():
        obj = tracks.get(oid)
        if not obj or item.state in ("REMOVED", "MISSING"):
            continue
        color = {"ATTENDED": (110, 230, 135), "PENDING": (30, 194, 255),
                 "ALERT": (42, 55, 255)}.get(item.state, (210, 210, 210))
        owner = f"P{item.placer_track_id}" if item.placer_track_id is not None else "--"
        label = f"O{oid}  {item.class_name}   |   placer {owner}   |   {item.state}"
        if item.state == "PENDING":
            left = max(0, item.leave_s + engine.config.alert_wait_s - record.timestamp_s)
            label += f"   {left:.2f}s"
        elif item.reason == "confirming_exit":
            label += "   / checking exit"
        elif item.reason == "placer_unobserved":
            label += "   / placer not visible"
        elif item.state == "UNKNOWN":
            label += "   / " + item.reason.replace("_", " ")
        if not obj.observed:
            label += "   / not visible"
        elif item.off_table_since is not None:
            label += "   / off table?"
        else:
            x1, y1, x2, y2 = map(round, obj.detection.bbox)
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 4)
            cv2.putText(frame, f"O{oid}", (x1, max(24, y1 - 8)), 0, 0.75, color, 2, cv2.LINE_AA)
        rows.append((label, color))

    for index, (label, color) in enumerate(rows):
        y = frame.shape[0] - 25 - (len(rows) - index - 1) * 46
        width = cv2.getTextSize(label, 0, 0.78, 2)[0][0]
        cv2.rectangle(frame, (16, y - 30), (width + 52, y + 11), (24, 24, 24), -1)
        cv2.rectangle(frame, (16, y - 30), (23, y + 11), color, -1)
        cv2.putText(frame, label, (35, y), 0, 0.78, color, 2, cv2.LINE_AA)


def replay(cache, video, metadata, config, output):
    profile = metadata["regions"]
    regions = Regions(profile["resolution"], profile["table"], profile["activity"], profile["reflections"])
    engine = EventEngine(regions.resolution, regions.on_table, config)
    changes, previous = [], {}
    count = alerts = 0
    fps = metadata["fps"]
    with ExitStack() as stack:
        cap = cv2.VideoCapture(str(video))
        stack.callback(cap.release)
        writer = cv2.VideoWriter(str(output / "events.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, regions.resolution)
        stack.callback(writer.release)
        if not cap.isOpened() or not writer.isOpened():
            raise RuntimeError("Failed to open event video input or output")
        records = stack.enter_context((cache / "frames.jsonl").open(encoding="utf-8"))
        log = stack.enter_context((output / "alerts.jsonl").open("w", encoding="utf-8"))
        for line in records:
            record = read_record(line)
            ok, frame = cap.read()
            if (not ok or frame.shape[1::-1] != regions.resolution
                    or record.frame_id != count or record.video_id != metadata["video_id"]):
                raise ValueError(f"Cache/video mismatch at frame {count}")
            for alert in engine.update(record):
                log.write(json.dumps(asdict(alert)) + "\n")
                alerts += 1
            for oid, item in engine.episodes.items():
                if previous.get(oid) != (item.episode_id, item.state):
                    changes.append(dict(frame_id=count, timestamp_s=record.timestamp_s, object_track_id=oid,
                                        episode_id=item.episode_id, state=item.state, reason=item.reason))
                    previous[oid] = item.episode_id, item.state
            render(frame, regions, record, engine)
            writer.write(frame)
            count += 1
        if not count or count != metadata["frame_count"] or cap.read()[0]:
            raise ValueError("Cache and video have different frame counts")

    check = cv2.VideoCapture(str(output / "events.mp4"))
    try:
        if not check.read()[0] or int(check.get(cv2.CAP_PROP_FRAME_COUNT)) != count:
            raise RuntimeError("Cannot read back the complete output video")
    finally:
        check.release()
    episodes = [{**asdict(item), "outcome": item.outcome}
                for item in [*engine.completed, *engine.episodes.values()]]
    return dict(video_id=engine.video_id, cache_key=metadata["cache_key"], frame_count=count,
                last_timestamp_s=engine.timestamp, alert_count=alerts, config=asdict(config),
                track_off_table=metadata.get("track_off_table", False), transitions=changes, episodes=episodes)


def run(cache: Path, video: Path | None, output_dir: Path, alert_wait_s: float = EventConfig.alert_wait_s):
    metadata = json.loads((cache / "metadata.json").read_text(encoding="utf-8"))
    video = video or Path(metadata["source_path"])
    if not video.is_absolute() and not video.is_file():
        video = ROOT / video
    if (metadata["schema_version"] != 1 or metadata["sample_stride"] != 1
            or not math.isfinite(metadata["fps"]) or metadata["fps"] <= 0):
        raise ValueError("Expected a P2 schema 1 cache with full sampling and positive FPS")
    if (sha256(video) != metadata["source_sha256"]
            or sha256(cache / "frames.jsonl") != metadata["file_sha256"]["frames.jsonl"]):
        raise ValueError("Source video or frame cache failed SHA-256 verification")
    config = EventConfig(missing_grace_s=metadata["object_tracker"]["missing_grace_s"],
                         alert_wait_s=alert_wait_s)
    sources = [Path(__file__), ROOT / "src/deskguard/event_engine.py", ROOT / "src/deskguard/roi.py",
               ROOT / "src/deskguard/association.py", ROOT / "scripts/run_perception.py"]
    hashes = {p.name: sha256(p) for p in sources}
    inputs = [sha256(cache / "metadata.json"), hashes, asdict(config)]
    key = hashlib.sha256(json.dumps(inputs, sort_keys=True).encode()).hexdigest()
    parent = output_dir / metadata["video_id"]
    output = parent / key[:16]
    parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        previous = json.loads((output / "summary.json").read_text(encoding="utf-8"))
        if any(sha256(output / name) != previous["file_sha256"][name] for name in ("events.mp4", "alerts.jsonl")):
            raise RuntimeError(f"Invalid existing output: {output}")
        print(f"Event output already exists: {output}")
        return
    with TemporaryDirectory(dir=parent, prefix=".events-") as scratch:
        stage = Path(scratch) / "complete"
        stage.mkdir()
        summary = replay(cache, video, metadata, config, stage)
        summary["implementation_sha256"] = hashes
        summary["file_sha256"] = {name: sha256(stage / name) for name in ("events.mp4", "alerts.jsonl")}
        (stage / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        stage.rename(output)
    print(f"{summary['frame_count']} frames, {summary['alert_count']} alerts: {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", required=True, type=Path, help="P2 directory containing metadata.json and frames.jsonl")
    parser.add_argument("--video", type=Path, help="Override source path after moving the original file")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs/p3")
    parser.add_argument("--alert-wait-s", type=float, default=EventConfig.alert_wait_s,
                        help="Override the wait for dev replay (default: 5 seconds)")
    args = parser.parse_args()
    run(args.cache, args.video, args.output_dir, args.alert_wait_s)

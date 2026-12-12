"""Replay verified caches without loading any manual annotations."""
import argparse
from collections import Counter
from dataclasses import asdict
import json
from pathlib import Path

import yaml

from run_events import ROOT, Regions, read_record, sha256
from deskguard.baselines import Comparison, METHODS
from deskguard.event_engine import EventConfig, EventEngine


def compare(caches, output, config_path):
    protocol = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    config = EventConfig(**protocol["event"])
    output.mkdir(parents=True, exist_ok=False)
    sources = [Path(__file__), Path(__file__).with_name("run_events.py"),
               *(ROOT / "src/deskguard" / name for name in
                 ("event_engine.py", "baselines.py", "association.py", "roi.py", "types.py"))]
    videos, seen = {}, set()
    with ((output / "alerts.jsonl").open("w", encoding="utf-8") as log,
          (output / "observations.jsonl").open("w", encoding="utf-8") as observations):
        for cache in caches:
            metadata = json.loads((cache / "metadata.json").read_bytes())
            vid = metadata["video_id"]
            if vid in protocol["duplicates"] or vid in videos or metadata["source_sha256"] in seen:
                raise ValueError(f"Duplicate or excluded video: {vid}")
            seen.add(metadata["source_sha256"])
            frames = cache / "frames.jsonl"
            if (metadata["schema_version"] != 1 or metadata["sample_stride"] != 1
                    or metadata["object_tracker"]["missing_grace_s"] != config.missing_grace_s
                    or sha256(frames) != metadata["file_sha256"]["frames.jsonl"]
                    or sha256(ROOT / metadata["source_path"]) != metadata["source_sha256"]):
                raise ValueError(f"Incompatible or changed cache: {cache}")
            r = metadata["regions"]
            regions = Regions(r["resolution"], r["table"], r["activity"], r["reflections"])
            engine = EventEngine(regions.resolution, regions.on_table, config)
            comparison = Comparison(engine, regions.in_activity)
            totals = Counter(dict.fromkeys(METHODS, 0))
            n = 0
            with frames.open(encoding="utf-8") as stream:
                for line in stream:
                    frame = read_record(line)
                    if frame.video_id != vid or frame.frame_id != n:
                        raise ValueError(f"Frame mismatch: {vid} at {n}")
                    for alert in comparison.update(frame):
                        totals[alert["method"]] += 1
                        log.write(json.dumps(alert) + "\n")
                    # Keep visible boxes with their model episode for independent matching later.
                    for obj in frame.objects:
                        item = engine.episodes.get(obj.track_id)
                        if (obj.observed and item and item.state not in ("REMOVED", "MISSING")
                                and regions.on_table(obj.detection)):
                            row = dict(video_id=vid, frame_id=n, object_track_id=obj.track_id,
                                       episode_id=item.episode_id, **asdict(obj.detection))
                            observations.write(json.dumps(row) + "\n")
                    n += 1
            if not n or n != metadata["frame_count"]:
                raise ValueError(f"Incomplete cache: {vid}")
            videos[vid] = dict(metadata=metadata, last_s=engine.timestamp, alerts=totals,
                               episodes=[asdict(e) for e in [*engine.completed, *engine.episodes.values()]])
            print(vid, n, dict(totals))
    summary = dict(protocol=protocol, videos=videos, implementation_sha256={p.name: sha256(p) for p in sources},
                   file_sha256={k: sha256(output / k) for k in ("alerts.jsonl", "observations.jsonl")})
    (output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/p5.yaml")
    args = parser.parse_args()
    compare(args.cache, args.output, args.config)

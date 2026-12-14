"""Run the three unchanged methods, then audit frozen labels and score their predictions."""

import argparse
from dataclasses import replace
import json
from pathlib import Path
from platform import python_version

import numpy as np
import yaml

from compare_events import compare
from run_events import ROOT, sha256
from smoke_models import with_pencil_prompt
from score_events import read_rows, score, write_rows
from deskguard.baselines import METHODS
from deskguard.event_metrics import evaluate, reference_from_rows


def validate_selection(metadata, frozen, duplicates):
    expected = {v: h for v, h in frozen["videos"].items() if v not in duplicates}
    actual = {m["video_id"]: m["source_sha256"] for m in metadata}
    if actual != expected or len(metadata) != len(actual):
        raise ValueError("Incomplete, repeated or changed video set")


def check_times(event, frames, times, wait):
    """Return whether a one-frame earlier return would cancel this positive."""
    for field in ("place", "leave", "return", "remove"):
        stamp = event[field + "_time"]
        index = frames[field + "_frame"]
        if bool(stamp) != bool(index) or (stamp and
                (not 0 <= int(index) < len(times) or times[int(index)] != float(stamp))):
            raise ValueError(f"Reviewed frame/PTS mismatch at {field}")
    if not frames["return_frame"]:
        return False
    i = int(frames["return_frame"])
    return i > 0 and times[i-1] <= float(event["leave_time"]) + wait < times[i]


def verify_metadata(metadata, frozen, protocol, camera):
    validate_selection(metadata, frozen, protocol["duplicates"])
    det = protocol["detection"]
    for m in metadata:
        group = Path(m["source_path"]).parent.name
        profile = camera["groups"][group]
        required = dict(camera=profile, regions=camera["cameras"][profile], batch_size=frozen["batch"],
                        object_model=frozen["model"], track_off_table=frozen["track_off_table"],
                        sample_stride=frozen["stride"], object_crop_xyxy=None, imgsz=det["imgsz"],
                        canonical_names=det["yoloe"], text_prompts=list(det["yoloe"]),
                        object_confidence=det["confidence"], nms_iou=det["nms_iou"],
                        weights_sha256=det["weights_sha256"], timestamp_fallback_frames=0)
        for key in ("implementation_sha256", "object_tracker", "person_confidence", "versions",
                    "device", "bytetrack_config_sha256"):
            required[key] = metadata[0][key]
        for key in ("replay_sha256", "replay_versions"):
            if m.get(key) != metadata[0].get(key):
                raise ValueError(f"Incompatible cache {m['video_id']}: {key}")
        for k, v in required.items():
            if m[k] != v:
                raise ValueError(f"Incompatible cache {m['video_id']}: {k}")


def audit_references(caches, metadata, labels, protocol):
    videos = {m["video_id"] for m in metadata}
    excluded = protocol["duplicates"]
    events = read_rows(labels / "events.csv", videos, excluded)
    boxes = read_rows(labels / "object_refs.csv", videos, excluded)
    new_videos = {k[0] for k, row in events.items() if row["preexisting"] == "0"}
    frames = read_rows(labels / "reviewed_frames.csv", new_videos, excluded)
    wait = protocol["event"]["alert_wait_s"]
    reviewed = {k for k, row in events.items() if row["preexisting"] == "0"}
    if set(frames) != reviewed or events.keys() != boxes.keys():
        raise ValueError("Missing or extra reference or frame decisions")
    refs, borderline = [], set()
    for path, m in zip(caches, metadata, strict=True):
        with (path / "frames.jsonl").open(encoding="utf-8") as stream:
            times = [json.loads(line)["timestamp_s"] for line in stream]
        for key, event in events.items():
            if key[0] != m["video_id"]:
                continue
            ref = reference_from_rows(event, boxes[key], times[-1], wait)
            if key in reviewed:
                near = check_times(event, frames[key], times, wait)
                if near and ref.positive:
                    borderline.add(key)
                place = int(frames[key]["place_frame"])
                removal = int(frames[key]["remove_frame"] or len(times))
                if not place <= ref.frame_id < removal:
                    raise ValueError(f"Reference outside visible period for {key}")
            refs.append(ref)
    return refs, borderline


def diagnostics(run, output, refs, borderline, protocol):
    audit = json.loads((output / "audit.json").read_bytes())
    mapping = {tuple(m["track"]): (tuple(m["reference"]), m["iou"]) for m in audit["mappings"]}
    inverse = {human: (*track[1:], overlap) for track, (human, overlap) in mapping.items()}
    alerts = [json.loads(line) for line in (run / "alerts.jsonl").read_text().splitlines()]
    cases = []
    for ref in refs:
        oid, episode, overlap = inverse.get(ref.key, (None, None, None))
        cases.append(dict(video_id=ref.video_id, object_id=ref.object_id, episode_id=ref.episode_id,
                          label=ref.class_name, frame=ref.frame_id, positive=ref.positive,
                          track=oid, track_episode=episode, iou=overlap, borderline=ref.key in borderline))
    write_rows(output / "reference_coverage.csv", cases, list(cases[0]))
    # Same predictions and one-to-one mapping. Change only the borderline
    # decision in memory, never the frozen CSV or the primary score.
    if borderline:
        alt = [replace(r, positive=False, expected_s=None) if r.key in borderline else r for r in refs]
        opts = protocol["event_matching"].copy()
        opts.pop("reference_iou")
        rows = [evaluate(method, alt, mapping, alerts, **opts)[0] for method in METHODS]
        write_rows(output / "sensitivity_earlier_return.csv", rows, list(rows[0]))


def main(manifest, labels, output, pencil_prompt=None):
    config = ROOT / "configs/p5.yaml"
    protocol = yaml.safe_load(config.read_bytes())
    protocol["detection"]["yoloe"] = with_pencil_prompt(protocol["detection"]["yoloe"], pencil_prompt)
    camera = yaml.safe_load((ROOT / "configs/event_cameras.yaml").read_bytes())
    frozen = json.loads((labels / "freeze.json").read_bytes())
    for path, expected in frozen["files"].items():
        if sha256(ROOT / path.replace("\\", "/")) != expected:
            raise ValueError(f"Frozen file changed: {path}")
    caches = [Path(s) for s in manifest.read_text(encoding="utf-8").splitlines()]
    metadata = [json.loads((c / "metadata.json").read_bytes()) for c in caches]
    verify_metadata(metadata, frozen, protocol, camera)
    output.mkdir(parents=True, exist_ok=False)
    run = output / "predictions"
    compare(caches, run, protocol)
    refs, borderline = audit_references(caches, metadata, labels, protocol)
    scores = output / "scores"
    score(run, labels / "events.csv", labels / "object_refs.csv", scores)
    diagnostics(run, scores, refs, borderline, protocol)
    record = dict(freeze=frozen, python=python_version(), numpy_runtime=np.__version__,
                  package_versions=metadata[0]["versions"], gpu=metadata[0]["gpu"],
                  text_prompts=metadata[0]["text_prompts"], object_tracker=metadata[0]["object_tracker"],
                  inference_sha256=metadata[0]["implementation_sha256"],
                  replay_sha256=metadata[0].get("replay_sha256"), replay_versions=metadata[0].get("replay_versions"),
                  event_sha256=json.loads((run / "summary.json").read_bytes())["implementation_sha256"],
                  cache_keys={m["video_id"]: m["cache_key"] for m in metadata},
                  parent_cache_keys={m["video_id"]: m["parent_cache_key"] for m in metadata if "parent_cache_key" in m},
                  evaluator_sha256=sha256(Path(__file__)), manifest_sha256=sha256(manifest),
                  camera_profiles=camera, borderline=sorted(borderline),
                  total_frames=sum(m["frame_count"] for m in metadata))
    (output / "run_config.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    print((scores / "event_metrics.csv").read_text(encoding="utf-8"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--pencil-prompt", choices=("pencil case", "zippered pouch"))
    args = parser.parse_args()
    main(args.manifest, ROOT / "dataset/annotations/p5_v1", args.output, args.pencil_prompt)

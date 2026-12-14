"""Re-track saved detections with the same people and timestamps, without loading models or labels."""
import argparse
from contextlib import ExitStack
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from run_events import detection
from run_perception import ROOT, ObjectTracker, Regions, sha256


def cache_key(inputs):
    return hashlib.sha256(json.dumps(inputs, sort_keys=True).encode()).hexdigest()


def verified_inputs(cache):
    meta = json.loads((cache / "metadata.json").read_bytes())
    inputs = {k: v for k, v in meta.items()
              if k not in ("cache_key", "frame_count", "timestamp_fallback_frames", "file_sha256")}
    if (not inputs.get("raw_candidates") or inputs["schema_version"] != 1
            or inputs["sample_stride"] != 1 or meta["timestamp_fallback_frames"]
            or meta["frame_count"] != inputs["source_frame_count"] or meta["frame_count"] <= 0
            or cache_key(inputs) != meta["cache_key"]):
        raise ValueError(f"Expected an intact full-rate --save-candidates cache: {cache}")
    for name in ("frames.jsonl", "candidates.jsonl"):
        if sha256(cache / name) != meta["file_sha256"][name]:
            raise ValueError(f"Changed {name} in {cache}")
    if sha256(ROOT / inputs["source_path"]) != inputs["source_sha256"]:
        raise ValueError(f"Changed source video for {cache}")
    del inputs["raw_candidates"]
    inputs["parent_cache_key"] = meta["cache_key"]
    inputs["parent_file_sha256"] = meta["file_sha256"]
    return inputs


def retrack(cache, dest, inputs):
    r = inputs["regions"]
    regions = Regions(r["resolution"], r["table"], r["activity"], r["reflections"])
    tracker = ObjectTracker(regions.resolution, on_table=regions.on_table, **inputs["object_tracker"])
    with ExitStack() as stack:
        cap = None
        if inputs["object_tracker"].get("dormant_s"):
            cap = cv2.VideoCapture(str(ROOT / inputs["source_path"]))
            stack.callback(cap.release)
        records = stack.enter_context((cache / "frames.jsonl").open(encoding="utf-8"))
        candidates = stack.enter_context((cache / "candidates.jsonl").open(encoding="utf-8"))
        output = stack.enter_context(dest.open("x", encoding="utf-8", newline="\n"))
        for i, line, raw in zip(range(inputs["source_frame_count"]), records, candidates, strict=True):
            row, boxes = json.loads(line), json.loads(raw)
            t = row["timestamp_s"]
            if (row["video_id"] != inputs["video_id"] or row["frame_id"] != i
                    or boxes["frame_id"] != i or boxes["timestamp_s"] != t):
                raise ValueError(f"Candidate alignment failure at {cache} frame {i}")
            frame = None
            if cap is not None:
                ok, frame = cap.read()
                if (not ok or frame.shape[1::-1] != regions.resolution
                        or round(cap.get(cv2.CAP_PROP_POS_MSEC) / 1000, 6) != t):
                    raise ValueError(f"Video alignment failure at {cache} frame {i}")
            tracks = tracker.update([detection(d) for d in boxes["objects"]], t, frame=frame)
            row["objects"] = [asdict(track) for track in tracks]
            output.write(json.dumps(row, separators=(",", ":")) + "\n")


def replay(manifest: Path, output: Path, deduplicate_objects=False, dormant_seconds=0.0, class_fusion=False):
    caches = [Path(s) for s in manifest.read_text(encoding="utf-8").splitlines()]
    if not caches or len(set(caches)) != len(caches):
        raise ValueError("Empty or repeated cache in manifest")
    sources = [Path(__file__), Path(__file__).with_name("run_events.py"),
               *(ROOT / "src/deskguard" / f for f in
                 ("object_tracker.py", "temporal.py", "roi.py", "types.py", "evaluator.py"))]
    hashes = {p.name: sha256(p) for p in sources}
    output.mkdir(parents=True, exist_ok=False)
    paths = []
    for cache in caches:
        inputs = verified_inputs(cache)
        # Keep the raw inference provenance separate from this tracker's implementation.
        inputs["replay_sha256"] = hashes
        inputs["replay_versions"] = {"opencv": cv2.__version__, "numpy": np.__version__}
        options = inputs["object_tracker"]
        for name, value in (("duplicate_filter", deduplicate_objects), ("dormant_s", dormant_seconds),
                            ("class_fusion", class_fusion)):
            options.pop(name, None)
            if value:
                options[name] = value
        key = cache_key(inputs)
        dest = output / key[:16]
        with TemporaryDirectory(dir=output) as scratch:
            stage = Path(scratch) / "complete"
            stage.mkdir()
            frames = stage / "frames.jsonl"
            retrack(cache, frames, inputs)
            meta = dict(inputs, cache_key=key, frame_count=inputs["source_frame_count"],
                        timestamp_fallback_frames=0, file_sha256={"frames.jsonl": sha256(frames)})
            (stage / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
            stage.rename(dest)
        paths.append(dest)
        print(inputs["video_id"], dest, flush=True)
    (output / "caches.txt").write_text("\n".join(map(str, paths)) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--deduplicate-objects", action="store_true")
    parser.add_argument("--dormant-seconds", type=float, choices=(3.0, 5.0), default=0.0)
    parser.add_argument("--class-fusion", action="store_true")
    replay(**vars(parser.parse_args()))

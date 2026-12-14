"""Build frame-only P2 caches in batches. No annotation input is used."""

import argparse
from contextlib import ExitStack
from dataclasses import asdict
from importlib.metadata import version
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
import yaml

from smoke_models import configure_yoloe, with_pencil_prompt
from run_perception import (ROOT, OBJECT_TRACKER_CONFIG, PERSON_CONF, detection_rows,
                            sha256, Regions, ObjectTracker, FrameRecord, PersonTrack, RejectedPerson)

BATCH = 8


def select_sources(folder, groups, duplicates):
    files = sorted(folder.glob("*/*.mp4"))
    hashes = {p.stem: sha256(p) for p in files}
    if not files or len(hashes) != len(files):
        raise ValueError("Missing inputs or non-unique video IDs")
    for copy, original in duplicates.items():
        if hashes[copy] != hashes[original]:
            raise ValueError(f"Duplicate content changed: {copy}")
    selected = [(p, hashes[p.stem], groups[p.parent.name]) for p in files if p.stem not in duplicates]
    if len({digest for _, digest, _ in selected}) != len(selected):
        raise ValueError("Unlisted duplicate")
    return selected


def batches(capture):
    previous = -1
    while True:
        images, times = [], []
        for _ in range(BATCH):
            ok, img = capture.read()
            if not ok:
                break
            t = round(capture.get(cv2.CAP_PROP_POS_MSEC) / 1000, 6)
            if not np.isfinite(t) or t < 0 or t <= previous:
                raise ValueError("Invalid video timestamp")
            images.append(img)
            times.append(t)
            previous = t
        if not images:
            return
        yield images, times


def process(capture, stream, meta, regions, models, tracker_path, candidates=None):
    from ultralytics.engine.results import Boxes
    from ultralytics.trackers.byte_tracker import BYTETracker
    from ultralytics.utils import IterableSimpleNamespace

    people = BYTETracker(IterableSimpleNamespace(**yaml.safe_load(tracker_path.read_bytes())))
    objects = ObjectTracker(regions.resolution, on_table=regions.on_table, **meta["object_tracker"])
    opts = dict(imgsz=meta["imgsz"], device=meta["device"], verbose=False, iou=meta["nms_iou"])
    count = 0
    for images, times in batches(capture):
        persons = models[0].predict(images, classes=[0], conf=PERSON_CONF, **opts)
        items = models[1].predict(images, conf=meta["object_confidence"], **opts)
        for frame, t, human, item in zip(images, times, persons, items, strict=True):
            if frame.shape[1::-1] != regions.resolution:
                raise ValueError("Uncalibrated resolution")
            hits = detection_rows(human, {"person": "person"}, PERSON_CONF)
            accepted, rejected = regions.filter_people(hits)
            data = np.asarray([[*d.bbox, d.confidence, 0] for d in accepted], np.float32).reshape(-1, 6)
            active = people.update(Boxes(data, frame.shape[:2]), frame)
            assigned = {int(row[-1]): int(row[4]) for row in active}
            tracks = [PersonTrack(pid, accepted[i], True, t, regions.in_activity(accepted[i].bbox))
                      for i, pid in sorted(assigned.items(), key=lambda pair: pair[1])]
            detections = detection_rows(item, meta["canonical_names"], meta["object_confidence"])
            if candidates is not None:
                candidates.write(json.dumps({"frame_id": count, "timestamp_s": t,
                                             "objects": [asdict(d) for d in detections]},
                                            separators=(",", ":")) + "\n")
            record = FrameRecord(meta["video_id"], count, t, tracks, objects.update(detections, t, frame=frame),
                                 [RejectedPerson(d, reason) for d, reason in rejected],
                                 [d for i, d in enumerate(accepted) if i not in assigned])
            stream.write(json.dumps(asdict(record), separators=(",", ":")) + "\n")
            count += 1
        if count % (BATCH * 32) == 0:
            print(f"{meta['video_id']}: {count}/{meta['source_frame_count']} frames", flush=True)
    if not count or count != meta["source_frame_count"]:
        raise ValueError(f"Decoded {count} of {meta['source_frame_count']} frames")
    return count


def main(output, deduplicate_objects=False, pencil_prompt=None, weights_dir=None, save_candidates=False,
         dormant_seconds=0.0, class_fusion=False):
    os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / "models/.ultralytics"))
    os.environ["YOLO_OFFLINE"] = "true"
    import torch
    import ultralytics
    from ultralytics import YOLO, YOLOE, settings

    protocol = yaml.safe_load((ROOT / "configs/p5.yaml").read_bytes())
    views = yaml.safe_load((ROOT / "configs/event_cameras.yaml").read_bytes())
    config = protocol["detection"]
    selected = select_sources(ROOT / "dataset/test", views["groups"], protocol["duplicates"])
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    weights = (ROOT / "models" if weights_dir is None else weights_dir).resolve()
    for name, expected in config["weights_sha256"].items():
        if sha256(weights / name) != expected:
            raise ValueError(f"Weight mismatch: {name}")
    settings.update({"weights_dir": str(weights), "sync": False})
    yolo = YOLO(str(weights / "yolo11s.pt"))
    model = YOLOE(str(weights / "yoloe-11s-seg.pt")).to(device)
    object_names = with_pencil_prompt(config["yoloe"], pencil_prompt)
    prompts = list(object_names)
    configure_yoloe(model, object_names, weights / "mobileclip_blt.ts")
    tracker = Path(ultralytics.__file__).parent / "cfg/trackers/bytetrack.yaml"
    sources = [Path(__file__), Path(__file__).with_name("run_perception.py"), Path(__file__).with_name("smoke_models.py"),
               *(ROOT / "src/deskguard" / f for f in
                 ("types.py", "roi.py", "object_tracker.py", "temporal.py", "evaluator.py"))]
    tracker_options = OBJECT_TRACKER_CONFIG.copy()
    if deduplicate_objects:
        tracker_options["duplicate_filter"] = True
    if dormant_seconds:
        tracker_options["dormant_s"] = dormant_seconds
    if class_fusion:
        tracker_options["class_fusion"] = True
    common = dict(schema_version=1, device=device, batch_size=BATCH, sample_stride=1,
                  object_model="yoloe", object_crop_xyxy=None, track_off_table=True,
                  text_prompts=prompts, canonical_names=object_names, imgsz=config["imgsz"],
                  person_confidence=PERSON_CONF, object_confidence=config["confidence"], nms_iou=config["nms_iou"],
                  object_tracker=tracker_options,
                  bytetrack_config_sha256=sha256(tracker),
                  weights_sha256=config["weights_sha256"], implementation_sha256={p.name: sha256(p) for p in sources},
                  versions={k: version(k) for k in ("torch", "ultralytics", "lap", "numpy", "clip")} | {"opencv": cv2.__version__},
                  gpu=torch.cuda.get_device_name(0) if device != "cpu" else None)
    if save_candidates:
        common["raw_candidates"] = True
    files = ("frames.jsonl", "candidates.jsonl") if save_candidates else ("frames.jsonl",)
    output.mkdir(parents=True, exist_ok=True)
    paths = []
    for path, digest, camera in selected:
        r = views["cameras"][camera]
        regions = Regions(r["resolution"], r["table"], r["activity"], r["reflections"])
        cap = cv2.VideoCapture(str(path))
        try:
            fps = cap.get(cv2.CAP_PROP_FPS)
            if not cap.isOpened() or not np.isfinite(fps) or fps <= 0:
                raise ValueError(f"Invalid video: {path}")
            meta = dict(common, video_id=path.stem, source_path=path.relative_to(ROOT).as_posix(),
                        source_sha256=digest, camera=camera, regions=r, fps=fps,
                        source_frame_count=int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
            key = hashlib.sha256(json.dumps(meta, sort_keys=True).encode()).hexdigest()
            dest = output / (path.stem + "_" + key[:16])
            paths.append(dest)
            if dest.exists():
                cached = json.loads((dest / "metadata.json").read_bytes())
                if (cached["cache_key"] != key or any(cached[k] != val for k, val in meta.items())
                        or any(sha256(dest / name) != cached["file_sha256"][name] for name in files)):
                    raise ValueError(f"Cache integrity failure: {dest}")
                print("Verified", dest, flush=True)
                continue
            with TemporaryDirectory(dir=output) as scratch:
                stage = Path(scratch) / "complete"
                stage.mkdir()
                with ExitStack() as files_open:
                    streams = {name: files_open.enter_context((stage / name).open("w", encoding="utf-8", newline="\n"))
                               for name in files}
                    count = process(cap, streams["frames.jsonl"], meta, regions, (yolo, model), tracker,
                                    candidates=streams.get("candidates.jsonl"))
                meta.update(cache_key=key, frame_count=count, timestamp_fallback_frames=0,
                            file_sha256={name: sha256(stage / name) for name in files})
                (stage / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
                stage.rename(dest)
                print(count, dest, flush=True)
        finally:
            cap.release()
    listing = "\n".join(map(str, paths)) + "\n"
    manifest = output / "caches.txt"
    if manifest.exists():
        if manifest.read_text(encoding="utf-8") != listing:
            raise ValueError("Output already has a different manifest. Use a new directory.")
    else:
        with manifest.open("x", encoding="utf-8") as f:
            f.write(listing)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--pencil-prompt", choices=("pencil case", "zippered pouch"))
    parser.add_argument("--deduplicate-objects", action="store_true")
    parser.add_argument("--dormant-seconds", type=float, choices=(3.0, 5.0), default=0.0)
    parser.add_argument("--class-fusion", action="store_true")
    parser.add_argument("--weights-dir", type=Path)
    parser.add_argument("--save-candidates", action="store_true",
                        help="Save pre-tracker detections for paired object-tracker replay.")
    args = parser.parse_args()
    main(args.output, args.deduplicate_objects, args.pencil_prompt, args.weights_dir, args.save_candidates,
         args.dormant_seconds, args.class_fusion)

"""Run and cache DeskGuard perception for one calibrated camera view."""

import argparse
import hashlib
import json
import math
import os
from contextlib import ExitStack
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import cv2
import numpy as np
import yaml

from smoke_models import PROMPTS, ROOT, SHARED_CLASSES, configure_yoloe, sha256, with_pencil_prompt

sys.path.insert(0, str(ROOT / "src"))
from deskguard.object_tracker import ObjectTracker
from deskguard.roi import Regions, restore_box
from deskguard.types import Detection, FrameRecord, PersonTrack, RejectedPerson


SCHEMA_VERSION = 1
PERSON_CONF = 0.10
OBJECT_CONF = 0.25
IMAGE_SIZE = 640
OBJECT_TRACKER_CONFIG = {"missing_grace_s": 2.0, "min_iou": 0.12, "max_center_distance": 0.035}
PRODUCTS = ("frames.jsonl", "overlay.mp4")


def detection_rows(result, names, confidence, crop=None):
    rows = []
    for x1, y1, x2, y2, score, class_id in result.boxes.data.cpu().tolist():
        class_name = result.names[int(class_id)]
        if class_name in names and score >= confidence and x2 > x1 and y2 > y1:
            box = (x1, y1, x2, y2)
            rows.append(Detection(names[class_name], restore_box(box, crop) if crop else box, score))
    return rows


def annotate(frame, regions, record):
    shapes = [(regions.table, (60, 225, 120), "TABLE"), (regions.activity, (255, 193, 52), "ACTIVITY")]
    shapes.extend((pane, (222, 120, 246), "REFLECTION") for pane in regions.reflections)
    for polygon, color, name in shapes:
        points = polygon.astype(np.int32)
        cv2.polylines(frame, [points], True, color, 3, cv2.LINE_AA)
        x, y = points[np.argmin(points[:, 1])]
        x, y = min(x + 5, frame.shape[1] - 150), max(y + 19, 25)
        cv2.putText(frame, name, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2, cv2.LINE_AA)

    cv2.rectangle(frame, (0, 0), (760, 37), (24, 24, 24), -1)
    header = (f"{record.video_id}  |  {record.timestamp_s:.2f}s  |  frame {record.frame_id}"
              f"  |  rejected persons {len(record.rejected_persons)}")
    cv2.putText(frame, header, (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.68, (255, 255, 255), 2, cv2.LINE_AA)

    for track in record.persons:
        label = f"P{track.track_id} {'IN' if track.in_activity_roi else 'OUT'}"
        color = (255, 185, 55) if track.in_activity_roi else (150, 175, 190)
        draw_track(frame, track, label, color)
    for track in record.objects:
        label = f"O{track.track_id} {track.detection.class_name}"
        color = (70, 236, 110)
        if not track.observed:
            label += " (last seen)"
            color = (155, 155, 155)
        draw_track(frame, track, label, color)


def draw_track(frame, track, label, color):
    x1, y1, x2, y2 = map(round, track.detection.bbox)
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 3 if track.observed else 1)
    (width, height), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.62, 2)
    x = min(x1, max(0, frame.shape[1] - width - 8))
    y = max(0, y1 - height - baseline - 7)
    cv2.rectangle(frame, (x, y), (x + width + 8, y + height + baseline + 7), color, -1)
    cv2.putText(frame, label, (x + 4, y + height + 2), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (18, 18, 18), 2, cv2.LINE_AA)


def run_video(capture, output, inputs, regions, weights_dir, tracker_path):
    from ultralytics import YOLO, YOLOE, settings
    from ultralytics.engine.results import Boxes
    from ultralytics.trackers.byte_tracker import BYTETracker
    from ultralytics.utils import IterableSimpleNamespace

    yolo = YOLO(str(weights_dir / "yolo11s.pt"))
    options = {"imgsz": IMAGE_SIZE, "device": inputs["device"], "verbose": False}
    names = {"person": "person"}
    crop = inputs["object_crop_xyxy"]
    backend = inputs["object_model"]
    shared_pass = backend == "yolo11" and crop is None
    if shared_pass:
        names.update(SHARED_CLASSES)
    yolo_ids = [idx for idx, label in yolo.names.items() if label in names]
    if backend == "yoloe":
        settings.update({"weights_dir": str(weights_dir), "sync": False})
        object_model = YOLOE(str(weights_dir / "yoloe-11s-seg.pt")).to(inputs["device"])
        object_names = inputs["canonical_names"]
        configure_yoloe(object_model, object_names, weights_dir / "mobileclip_blt.ts")
        object_options = {}
    elif not shared_pass:
        object_model = yolo
        object_names = SHARED_CLASSES
        object_options = {"classes": [idx for idx, label in yolo.names.items() if label in SHARED_CLASSES]}

    tracker_settings = yaml.safe_load(tracker_path.read_text(encoding="utf-8"))
    people = BYTETracker(IterableSimpleNamespace(**tracker_settings))
    objects = ObjectTracker(regions.resolution, on_table=regions.on_table, **inputs["object_tracker"])
    fps = inputs["fps"]
    frame_id, timestamp, fallback_frames = 0, -1.0, 0

    with ExitStack() as stack:
        writer = cv2.VideoWriter(str(output / "overlay.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, regions.resolution)
        stack.callback(writer.release)
        if not writer.isOpened():
            raise RuntimeError("Could not create the perception overlay video")
        cache = stack.enter_context((output / "frames.jsonl").open("w", encoding="utf-8", newline="\n"))
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            pts = capture.get(cv2.CAP_PROP_POS_MSEC) / 1000
            if not math.isfinite(pts) or pts < 0 or pts <= timestamp:
                pts = 0 if frame_id == 0 else timestamp + 1 / fps
                fallback_frames += 1
            timestamp = round(pts, 6)

            results = yolo.predict(frame, classes=yolo_ids, conf=PERSON_CONF, **options)[0]
            hits = detection_rows(results, names, PERSON_CONF)
            accepted, rejected = regions.filter_people([hit for hit in hits if hit.class_name == "person"])
            person_array = np.asarray([[*hit.bbox, hit.confidence, 0] for hit in accepted], dtype=np.float32).reshape(-1, 6)
            active = people.update(Boxes(person_array, frame.shape[:2]), frame)
            assigned = {int(row[-1]): int(row[4]) for row in active}
            person_tracks = [PersonTrack(track_id, accepted[idx], True, timestamp, regions.in_activity(accepted[idx].bbox))
                             for idx, track_id in sorted(assigned.items(), key=lambda pair: pair[1])]

            if shared_pass:
                candidates = [hit for hit in hits if hit.class_name != "person" and hit.confidence >= OBJECT_CONF]
            else:
                view = frame if crop is None else frame[crop[1]:crop[3], crop[0]:crop[2]]
                result = object_model.predict(view, conf=OBJECT_CONF, **options, **object_options)[0]
                candidates = detection_rows(result, object_names, OBJECT_CONF, crop)
            if not inputs["track_off_table"]:
                candidates = [hit for hit in candidates if regions.on_table(hit)]
            tracks = objects.update(candidates, timestamp, frame=frame)
            record = FrameRecord(
                inputs["video_id"], frame_id, timestamp, person_tracks, tracks,
                [RejectedPerson(hit, reason) for hit, reason in rejected],
                [hit for idx, hit in enumerate(accepted) if idx not in assigned],
            )
            cache.write(json.dumps(asdict(record), separators=(",", ":")) + "\n")
            annotate(frame, regions, record)
            writer.write(frame)
            frame_id += 1

    if not frame_id or (inputs["source_frame_count"] > 0 and frame_id != inputs["source_frame_count"]):
        raise RuntimeError(f"Decoded {frame_id} of {inputs['source_frame_count']} source frames")
    return frame_id, fallback_frames


def run(args):
    os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / "models" / ".ultralytics"))
    import torch
    import ultralytics

    cameras = yaml.safe_load(args.config.read_text(encoding="utf-8"))["cameras"]
    if args.camera not in cameras:
        raise ValueError(f"Unknown camera {args.camera!r}; choose from {', '.join(cameras)}")
    profile = cameras[args.camera]
    regions = Regions(profile["resolution"], profile["table"], profile["activity"], profile["reflections"])
    weights_dir = args.weights_dir.resolve()
    weights = ["yolo11s.pt"]
    if args.object_model == "yoloe":
        weights.extend(("yoloe-11s-seg.pt", "mobileclip_blt.ts"))
    tracker_path = Path(ultralytics.__file__).parent / "cfg" / "trackers" / "bytetrack.yaml"
    width, height = regions.resolution

    with ExitStack() as stack:
        capture = cv2.VideoCapture(str(args.video.resolve()))
        stack.callback(capture.release)
        fps = capture.get(cv2.CAP_PROP_FPS)
        actual_size = (int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)), int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)))
        if not capture.isOpened() or not math.isfinite(fps) or fps <= 0:
            raise ValueError(f"Could not read video metadata for {args.video}")
        if actual_size != (width, height):
            raise ValueError(f"Video resolution {actual_size} does not match camera {args.camera}: {(width, height)}")
        device = args.device or ("cuda:0" if torch.cuda.is_available() else "cpu")
        object_names = with_pencil_prompt(PROMPTS, args.pencil_prompt) if args.object_model == "yoloe" else SHARED_CLASSES
        # Editing the downstream event rules must not invalidate perception.
        implementation = [Path(__file__), Path(__file__).with_name("smoke_models.py"),
                          *(ROOT / "src" / "deskguard" / name for name in
                            ("types.py", "roi.py", "object_tracker.py", "temporal.py", "evaluator.py"))]
        tracker_options = OBJECT_TRACKER_CONFIG.copy()
        if args.deduplicate_objects:
            tracker_options["duplicate_filter"] = True
        if args.dormant_seconds:
            tracker_options["dormant_s"] = args.dormant_seconds
        if args.class_fusion:
            tracker_options["class_fusion"] = True
        inputs = {
            "schema_version": SCHEMA_VERSION,
            "video_id": args.video.stem,
            "source_sha256": sha256(args.video),
            "source_frame_count": int(capture.get(cv2.CAP_PROP_FRAME_COUNT)),
            "fps": fps,
            "sample_stride": 1,
            "camera": args.camera,
            "regions": profile,
            "object_crop_xyxy": regions.crop_bounds(profile["crop_padding_px"]) if args.crop_objects else None,
            "object_model": args.object_model,
            "track_off_table": args.track_off_table,
            "canonical_names": object_names,
            "text_prompts": list(object_names) if args.object_model == "yoloe" else [],
            "object_tracker": tracker_options,
            "imgsz": IMAGE_SIZE,
            "person_confidence": PERSON_CONF,
            "object_confidence": OBJECT_CONF,
            "weights_sha256": {file: sha256(weights_dir / file) for file in weights},
            "bytetrack_config_sha256": sha256(tracker_path),
            "implementation_sha256": {path.name: sha256(path) for path in sorted(implementation)},
            "device": device,
            "gpu": torch.cuda.get_device_name(torch.device(device)) if device.startswith("cuda") else None,
            "versions": {"ultralytics": ultralytics.__version__, "torch": torch.__version__,
                         "opencv": cv2.__version__, "numpy": np.__version__, "lap": version("lap")},
        }
        key = hashlib.sha256(json.dumps(inputs, sort_keys=True).encode("utf-8")).hexdigest()
        parent = args.output_dir.resolve() / args.video.stem
        parent.mkdir(parents=True, exist_ok=True)
        output = parent / key[:16]
        if output.is_dir():
            metadata = json.loads((output / "metadata.json").read_text(encoding="utf-8"))
            if (metadata["cache_key"] != key
                    or any(sha256(output / file) != metadata["file_sha256"][file] for file in PRODUCTS)):
                raise RuntimeError(f"Cache files failed integrity verification in {output}")
            print(f"Cache hit: {output}")
            return

        with TemporaryDirectory(dir=parent, prefix=".perception-") as scratch:
            stage = Path(scratch) / "complete"
            stage.mkdir()
            frame_count, fallbacks = run_video(capture, stage, inputs, regions, weights_dir, tracker_path)
            metadata = {**inputs, "source_path": str(args.video), "cache_key": key, "frame_count": frame_count,
                        "timestamp_fallback_frames": fallbacks, "file_sha256": {file: sha256(stage / file) for file in PRODUCTS}}
            (stage / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
            try:
                stage.rename(output)
            except FileExistsError:
                # Another completed invocation of this identical key published first.
                if not (output / "metadata.json").is_file():
                    raise
        print(f"Processed {frame_count} frames: {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--camera", required=True, help="A calibrated key in configs/rois.yaml.")
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "rois.yaml")
    parser.add_argument("--object-model", choices=("yolo11", "yoloe"), default="yolo11")
    parser.add_argument("--pencil-prompt", choices=("pencil case", "zippered pouch"))
    parser.add_argument("--deduplicate-objects", action="store_true",
                        help="Suppress overlapping duplicate object proposals before tracking.")
    parser.add_argument("--dormant-seconds", type=float, choices=(3.0, 5.0), default=0.0)
    parser.add_argument("--class-fusion", action="store_true")
    parser.add_argument("--track-off-table", action="store_true",
                        help="Keep off-table observations for the event engine to confirm removal.")
    parser.add_argument("--crop-objects", action="store_true", help="Run only the object branch on the padded table crop.")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs" / "p2")
    parser.add_argument("--weights-dir", type=Path, default=ROOT / "models")
    parser.add_argument("--device", choices=("cpu", "cuda:0"))
    args = parser.parse_args()
    if args.pencil_prompt and args.object_model != "yoloe":
        parser.error("--pencil-prompt requires --object-model yoloe")
    for path in (args.video, args.config):
        if not path.is_file():
            parser.error(f"file not found: {path}")
    run(args)


if __name__ == "__main__":
    main()

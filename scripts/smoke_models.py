"""Run one DeskGuard detection or person-tracking smoke test."""

import argparse
import hashlib
import json
import math
import os
from collections import Counter
from contextlib import ExitStack
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
WEIGHT_NAMES = {
    "yolo11": "yolo11s.pt",
    "yoloe": "yoloe-11s-seg.pt",
    "bytetrack": "yolo11s.pt",
}
SHARED_CLASSES = {"cup": "cup", "book": "book", "cell phone": "cell_phone"}
PROMPTS = {"cup": "cup", "book": "book", "mobile phone": "cell_phone", "pencil case": "pencil_case"}


def with_pencil_prompt(names, prompt):
    if prompt is None:
        return names
    return {prompt if label == "pencil_case" else key: label for key, label in names.items()}


def configure_yoloe(model, names, encoder_path):
    prompts = list(names)
    if os.name != "nt" or str(encoder_path).isascii():
        model.set_classes(prompts, model.get_text_pe(prompts))
        return

    # The native TorchScript filename loader can fail on non-ASCII paths on Windows.
    from unittest.mock import patch
    import torch

    original_load = torch.jit.load

    def load_from_stream(file, *args, **kwargs):
        if isinstance(file, (str, Path)) and Path(file) == encoder_path:
            with encoder_path.open("rb") as stream:
                return original_load(stream, *args, **kwargs)
        return original_load(file, *args, **kwargs)

    with patch.object(torch.jit, "load", load_from_stream):
        model.set_classes(prompts, model.get_text_pe(prompts))


COLORS = {
    "cup": (80, 235, 105),
    "book": (255, 205, 65),
    "cell_phone": (190, 105, 255),
    "pencil_case": (45, 185, 255),
}
TRACK_COLORS = ((80, 235, 105), (255, 205, 65), (45, 185, 255), (190, 105, 255))


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def boxes_from_result(result, class_names):
    boxes = result.boxes.cpu().numpy()
    ids = boxes.id if boxes.id is not None else [None] * len(boxes)
    return [
        {
            "class_name": class_names[result.names[int(class_id)]],
            "bbox": [round(float(value), 2) for value in bbox],
            "confidence": round(float(confidence), 5),
            "track_id": int(track_id) if track_id is not None else None,
        }
        for bbox, confidence, class_id, track_id in zip(boxes.xyxy, boxes.conf, boxes.cls, ids, strict=True)
    ]


def draw_frame(cv2, frame, header, records):
    cv2.rectangle(frame, (0, 0), (680, 43), (24, 24, 24), -1)
    cv2.putText(frame, header, (12, 29), cv2.FONT_HERSHEY_SIMPLEX, 0.78, (255, 255, 255), 2, cv2.LINE_AA)
    for record in records:
        class_name = record["class_name"]
        track_id = record["track_id"]
        color = COLORS.get(class_name, (165, 165, 165))
        label = class_name
        if track_id is not None:
            color = TRACK_COLORS[(track_id - 1) % len(TRACK_COLORS)]
            label = f"{class_name} #{track_id}"
        elif class_name == "person":
            label = "person (no ID)"
        label = f"{label} {record['confidence']:.2f}"
        x1, y1, x2, y2 = map(round, record["bbox"])
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 3)
        (width, height), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.66, 2)
        top = max(0, y1 - height - baseline - 8)
        cv2.rectangle(frame, (x1, top), (x1 + width + 8, top + height + baseline + 8), color, -1)
        cv2.putText(frame, label, (x1 + 4, top + height + 3), cv2.FONT_HERSHEY_SIMPLEX, 0.66, (15, 15, 15), 2, cv2.LINE_AA)


def run(args):
    os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / "models" / ".ultralytics"))
    import cv2
    import torch
    import ultralytics
    from ultralytics import YOLO, YOLOE

    weights = args.weights.resolve()
    video = args.video.resolve()
    name = f"{video.stem}-{args.model}"
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    device = args.device or ("cuda:0" if torch.cuda.is_available() else "cpu")
    tracking = args.model == "bytetrack"
    confidence = args.conf if args.conf is not None else (0.10 if tracking else 0.25)
    options = {"device": device, "conf": confidence, "imgsz": args.imgsz, "verbose": False}
    tracker_path = None
    tracker_hash = None
    encoder = None

    if args.model == "yoloe":
        encoder = weights.with_name("mobileclip_blt.ts")
        if not encoder.is_file():
            raise FileNotFoundError(encoder)
        ultralytics.settings.update({"weights_dir": str(weights.parent), "sync": False})
        model = YOLOE(str(weights)).to(device)
        class_names = PROMPTS
        configure_yoloe(model, class_names, encoder)
    else:
        model = YOLO(str(weights))
        class_names = {"person": "person"} if tracking else SHARED_CLASSES
        class_ids = [class_id for class_id, label in model.names.items() if label in class_names]
        if len(class_ids) != len(class_names):
            raise ValueError(f"{weights.name} does not contain the required classes {list(class_names)}")
        options["classes"] = class_ids
        if tracking:
            tracker_path = Path(ultralytics.__file__).parent / "cfg" / "trackers" / "bytetrack.yaml"
            tracker_hash = sha256(tracker_path)

    frame_count = 0
    frame_hits = Counter()
    box_counts = Counter()
    id_frames = Counter()
    simultaneous_ids = Counter()
    inference_ms = 0.0
    with ExitStack() as stack:
        capture = cv2.VideoCapture(str(video))
        stack.callback(capture.release)
        fps = capture.get(cv2.CAP_PROP_FPS)
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        expected_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        if not capture.isOpened() or not math.isfinite(fps) or min(fps, width, height) <= 0:
            raise RuntimeError(f"Unable to read video metadata: {video}")
        writer = cv2.VideoWriter(str(output / f"{name}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
        stack.callback(writer.release)
        if not writer.isOpened():
            raise RuntimeError(f"Unable to create MP4 in {output}")
        log = stack.enter_context((output / f"{name}.jsonl").open("w", encoding="utf-8"))

        while True:
            ok, frame = capture.read()
            if not ok:
                break
            pts_ms = capture.get(cv2.CAP_PROP_POS_MSEC)
            timestamp = pts_ms / 1000 if pts_ms > 0 else frame_count / fps
            if tracking:
                result = model.track(frame, tracker=str(tracker_path), persist=True, **options)[0]
            else:
                result = model.predict(frame, **options)[0]
            inference_ms += result.speed["inference"]
            records = boxes_from_result(result, class_names)
            ids = {record["track_id"] for record in records if record["track_id"] is not None}
            frame_hits.update({record["class_name"] for record in records})
            box_counts.update(record["class_name"] for record in records)
            if tracking:
                id_frames.update(ids)
                simultaneous_ids[len(ids)] += 1
            log.write(json.dumps({"frame_id": frame_count, "timestamp_s": round(timestamp, 6), "boxes": records}) + "\n")
            draw_frame(cv2, frame, f"{name}  |  {timestamp:.2f}s  |  frame {frame_count}", records)
            writer.write(frame)
            frame_count += 1

    if not frame_count or (expected_frames and frame_count != expected_frames):
        raise RuntimeError(f"Decoded {frame_count} of {expected_frames} frames from {video}")

    summary = {
        "video": str(args.video),
        "video_sha256": sha256(video),
        "model": args.model,
        "weights_sha256": sha256(weights),
        "weights": weights.name,
        "text_encoder_sha256": sha256(encoder) if encoder else None,
        "tracker_config_sha256": tracker_hash,
        "prompts": list(PROMPTS) if encoder else None,
        "confidence": confidence,
        "imgsz": args.imgsz,
        "device": device,
        "gpu": torch.cuda.get_device_name(torch.device(device)) if device.startswith("cuda") else None,
        "ultralytics": ultralytics.__version__,
        "torch": torch.__version__,
        "opencv": cv2.__version__,
        "frames": frame_count,
        "fps": fps,
        "resolution": [width, height],
        "mean_inference_ms": round(inference_ms / frame_count, 2),
        "frames_with_class": {label: frame_hits[label] for label in class_names.values()},
        "boxes_per_class": {label: box_counts[label] for label in class_names.values()},
        "frames_per_track_id": dict(sorted(id_frames.items())),
        "frames_by_simultaneous_ids": dict(sorted(simultaneous_ids.items())),
    }
    (output / f"{name}.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--model", choices=WEIGHT_NAMES, required=True)
    parser.add_argument("--weights", type=Path, help="Optional local checkpoint override.")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs" / "p1")
    parser.add_argument("--device", choices=("cpu", "cuda:0"), help="Defaults to the available device.")
    parser.add_argument("--conf", type=float, help="Defaults to 0.25 for detection and 0.10 for tracking.")
    parser.add_argument("--imgsz", type=int, default=640)
    args = parser.parse_args()
    args.weights = args.weights or ROOT / "models" / WEIGHT_NAMES[args.model]
    for path in (args.video, args.weights):
        if not path.is_file():
            parser.error(f"file not found: {path}")
    if args.conf is not None and not 0 < args.conf <= 1:
        parser.error("--conf must be greater than 0 and no greater than 1")
    if args.imgsz < 32:
        parser.error("--imgsz must be at least 32")
    run(args)


if __name__ == "__main__":
    main()

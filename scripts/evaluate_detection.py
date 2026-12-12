"""Paired full-frame YOLO11 / YOLOE benchmark on frozen Labelme frames."""

import argparse
import csv
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import platform
from statistics import mean
from time import perf_counter

import cv2
import numpy as np
import yaml

from run_perception import ROOT, detection_rows, sha256
from deskguard.evaluator import counts, match_boxes, metrics
from deskguard.types import Detection


def load_samples(split, protocol):
    base = ROOT / "dataset/annotations/detection"
    manifest = base / "manifest.csv"
    config = protocol["detection"]
    if sha256(manifest) != config["manifest_sha256"]:
        raise ValueError("Manifest differs from the frozen selection")
    digest = hashlib.sha256()
    samples = {}
    with manifest.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["split"] != split:
                continue
            key = row["image_path"]
            if key in samples or row["video_id"] in protocol["duplicates"]:
                raise ValueError(f"Duplicate sample: {key}")
            image, label = base / key, base / row["label_path"]
            for path in (image, label):
                digest.update(bytes.fromhex(sha256(path)))
            data = json.loads(label.read_bytes())
            size = data["imageWidth"], data["imageHeight"]
            if data["imagePath"] != image.name or cv2.imread(str(image)).shape[1::-1] != size:
                raise ValueError(f"Image/annotation mismatch: {key}")
            truth = []
            for shape in data["shapes"]:
                name = shape["label"]
                if shape["shape_type"] != "rectangle" or name not in config["yoloe"].values():
                    raise ValueError(f"Invalid annotation: {key}")
                (x1, y1), (x2, y2) = shape["points"]
                left, right = sorted((x1, x2))
                top, bottom = sorted((y1, y2))
                if not (0 <= left < right <= size[0] and 0 <= top < bottom <= size[1]):
                    raise ValueError(f"Invalid box: {key}")
                truth.append(Detection(name, (left, top, right, bottom), 1.0))
            samples[key] = image, truth
    if not samples or digest.hexdigest() != config["samples_sha256"][split]:
        raise ValueError("Image/label hashes differ from the frozen selection")
    return samples


def infer(method, config, samples, device):
    import torch
    from ultralytics import YOLO, YOLOE, settings

    weights = ROOT / "models"
    names = config[method]
    options = dict(conf=config["confidence"], iou=config["nms_iou"], imgsz=config["imgsz"],
                   verbose=False, device=device)
    if method == "yolo11":
        model = YOLO(str(weights / "yolo11s.pt"))
        options["classes"] = [k for k, v in model.names.items() if v in names]
    else:
        settings.update({"weights_dir": str(weights), "sync": False})
        model = YOLOE(str(weights / "yoloe-11s-seg.pt")).to(device)
        prompts = list(names)
        model.set_classes(prompts, model.get_text_pe(prompts))

    # Warm-up is excluded. Time batch-one predict, excluding JPEG decode and scoring.
    model.predict(cv2.imread(str(next(iter(samples.values()))[0])), **options)
    for key, (path, _) in samples.items():
        frame = cv2.imread(str(path))
        if device != "cpu":
            torch.cuda.synchronize()
        start = perf_counter()
        result = model.predict(frame, **options)[0]
        if device != "cpu":
            torch.cuda.synchronize()
        ms = (perf_counter() - start) * 1000
        yield key, detection_rows(result, names, config["confidence"]), ms


def benchmark(method, config, samples, device, log, failures):
    shared = list(config["yolo11"].values())
    supported = set(config[method].values())
    totals = {label: [0, 0, 0] for label in config["yoloe"].values()}
    times = []
    for key, preds, ms in infer(method, config, samples, device):
        truth = samples[key][1]
        matches = match_boxes(truth, preds, config["match_iou"])
        times.append(ms)
        for label, total in totals.items():
            for i, n in enumerate(counts(truth, preds, matches, label)):
                total[i] += n
        used = {j for j, _ in matches.values()}
        for i, pred in enumerate(preds):
            if i not in matches:
                failures.writerow([method, key, "FP", pred.class_name, i])
        for j, obj in enumerate(truth):
            if j not in used and obj.class_name in supported:
                failures.writerow([method, key, "FN", obj.class_name, j])
        log.write(json.dumps(dict(method=method, image=key, ms=ms,
                                  predictions=[asdict(p) for p in preds], matches=matches)) + "\n")

    totals["shared_micro"] = [sum(totals[k][i] for k in shared) for i in range(3)]
    for label, (tp, fp, fn) in totals.items():
        values = [tp, fp, fn, *metrics(tp, fp, fn)]
        if label not in supported and label != "shared_micro":
            values = [None] * 6
        group = "shared" if label in shared or label == "shared_micro" else "additional"
        yield [method, group, label, tp + fn, *("N/A" if v is None else v for v in values),
               len(times), round(mean(times), 4)]


def run(split, output, config_path):
    os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / "models/.ultralytics"))
    os.environ["YOLO_OFFLINE"] = "true"
    import torch
    import ultralytics

    protocol = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    config = protocol["detection"]
    samples = load_samples(split, protocol)
    for name, expected in config["weights_sha256"].items():
        if sha256(ROOT / "models" / name) != expected:
            raise ValueError(f"Weight mismatch: {name}")
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    output.mkdir(parents=True, exist_ok=False)
    sources = [Path(__file__), Path(__file__).with_name("run_perception.py"),
               *(ROOT / "src/deskguard" / f for f in ("types.py", "roi.py", "evaluator.py"))]
    protocol.update(split=split, implementation_sha256={p.name: sha256(p) for p in sources},
                    config_sha256=sha256(config_path))
    (output / "run_config.yaml").write_text(yaml.safe_dump(protocol, sort_keys=False), encoding="utf-8")
    environment = dict(python=platform.python_version(), torch=str(torch.__version__),
                       ultralytics=ultralytics.__version__, numpy=np.__version__, opencv=cv2.__version__,
                       device=device, gpu=torch.cuda.get_device_name(0) if device != "cpu" else None)
    (output / "environment.txt").write_text(json.dumps(environment, indent=2), encoding="utf-8")
    print(split, len(samples), environment, flush=True)
    with ((output / "predictions.jsonl").open("w", encoding="utf-8") as log,
          (output / "failures.csv").open("w", encoding="utf-8", newline="") as errors,
          (output / "detection_metrics.csv").open("w", encoding="utf-8", newline="") as report):
        failures, table = csv.writer(errors), csv.writer(report)
        failures.writerow(["method", "image", "error", "class", "index_in_predictions_or_shapes"])
        table.writerow(["method", "group", "class", "support", "tp", "fp", "fn", "precision",
                        "recall", "f1", "images", "mean_predict_ms"])
        for method in ("yolo11", "yoloe"):
            for row in benchmark(method, config, samples, device, log, failures):
                table.writerow(row)
                print(*row, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=["dev", "test"], required=True)
    parser.add_argument("--output", type=Path, required=True, help="New experiment directory")
    parser.add_argument("--config", type=Path, default=ROOT / "configs/p5.yaml")
    args = parser.parse_args()
    run(args.split, args.output, args.config)

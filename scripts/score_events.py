"""Score a completed comparison against independently reviewed CSVs only."""

import argparse
import csv
import json
from pathlib import Path

from run_events import sha256
from deskguard.baselines import METHODS
from deskguard.event_metrics import evaluate, map_episodes, reference_from_rows


def read_rows(path, videos, excluded):
    rows = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            vid = row["video_id"]
            if vid in excluded:
                continue
            key = vid, row["object_id"], int(row.get("episode_id") or 1)
            if vid not in videos or key in rows or not key[1] or key[2] < 1:
                raise ValueError(f"Unexpected or duplicate episode: {key}")
            rows[key] = row
    if {k[0] for k in rows} != set(videos):
        raise ValueError("Label and prediction video sets differ")
    return rows


def write_rows(path, rows, fields):
    with path.open("w", encoding="utf-8", newline="") as stream:
        table = csv.DictWriter(stream, fieldnames=fields)
        table.writeheader()
        for row in rows:
            table.writerow({k: v if v is not None else "N/A" for k, v in row.items()})


def score(run, events, boxes, output):
    summary = json.loads((run / "summary.json").read_bytes())
    protocol, videos = summary["protocol"], summary["videos"]
    for name in ("alerts.jsonl", "observations.jsonl"):
        if sha256(run / name) != summary["file_sha256"][name]:
            raise ValueError(f"Changed comparison file: {name}")
    annotations = read_rows(events, videos, protocol["duplicates"])
    rectangles = read_rows(boxes, videos, protocol["duplicates"])
    if annotations.keys() != rectangles.keys():
        raise ValueError("Every event requires a matching reference rectangle")
    refs = []
    for key, annotation in annotations.items():
        video = videos[key[0]]
        ref = reference_from_rows(annotation, rectangles[key], video["last_s"], protocol["event"]["alert_wait_s"])
        metadata = video["metadata"]
        width, height = metadata["regions"]["resolution"]
        if not (0 <= ref.frame_id < metadata["frame_count"] and ref.bbox[2] <= width and ref.bbox[3] <= height):
            raise ValueError(f"Reference frame or box out of range: {key}")
        refs.append(ref)

    options = protocol["event_matching"].copy()
    with (run / "observations.jsonl").open(encoding="utf-8") as stream:
        mapping = map_episodes(refs, map(json.loads, stream), options.pop("reference_iou"))
    alerts = [json.loads(line) for line in (run / "alerts.jsonl").read_text().splitlines()]
    results, details = [], []
    for method in METHODS:
        row, cases = evaluate(method, refs, mapping, alerts, **options)
        results.append(row)
        details.extend(cases)
    output.mkdir(parents=True, exist_ok=False)
    write_rows(output / "event_metrics.csv", results, list(results[0]))
    fields = ["method", "video_id", "object_id", "episode_id", "track_id", "track_episode",
              "iou", "expected_s", "alert_s", "status", "reason", "delay_s"]
    write_rows(output / "matched_events.csv", details, fields)
    write_rows(output / "failures.csv", [d for d in details if d["status"] in ("FP", "FN")], fields)
    audit = dict(summary_sha256=sha256(run / "summary.json"), events_sha256=sha256(events),
                 refs_sha256=sha256(boxes), protocol=protocol,
                 implementation_sha256={p.name: sha256(p) for p in
                    (Path(__file__), *(Path(__file__).parents[1] / "src/deskguard" / f
                                       for f in ("event_metrics.py", "evaluator.py", "baselines.py")))},
                 mappings=[dict(track=k, reference=v, iou=i) for k, (v, i) in mapping.items()],
                 unmatched_refs=sorted({r.key for r in refs} - {v for v, _ in mapping.values()}))
    (output / "audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("run", "events", "boxes", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    score(args.run, args.events, args.boxes, args.output)

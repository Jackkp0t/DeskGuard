"""Synthetic cache integration test. All media and logs stay in a temporary directory."""

from dataclasses import asdict
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

import cv2
import numpy as np

from deskguard.types import Detection, FrameRecord, PersonTrack, Track


class EventReplayTests(unittest.TestCase):
    def test_single_alert_from_cache_and_reject_changed_input(self):
        with TemporaryDirectory() as scratch:
            folder = Path(scratch)
            source = folder / "synthetic.mp4"
            frames = folder / "frames.jsonl"
            size = (960, 540)
            writer = cv2.VideoWriter(str(source), cv2.VideoWriter_fourcc(*"mp4v"), 2, size)
            self.assertTrue(writer.isOpened())
            try:
                with frames.open("w", encoding="utf-8") as stream:
                    for i in range(23):
                        t = i / 2
                        x = 350 if t < 5 else 750
                        body = Detection("person", (x, 30, x + 160, 420), 0.9)
                        cup = Detection("cup", (420, 320, 460, 400), 0.8)
                        record = FrameRecord("synthetic", i, t, [PersonTrack(8, body, True, t, t < 5)],
                                             [Track(3, cup, True, t)] if t >= 3.5 else [])
                        stream.write(json.dumps(asdict(record)) + "\n")
                        writer.write(np.zeros((size[1], size[0], 3), dtype=np.uint8))
            finally:
                writer.release()
            metadata = {
                "schema_version": 1, "video_id": "synthetic", "cache_key": "test",
                "fps": 2, "frame_count": 23, "sample_stride": 1, "source_path": str(source),
                "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
                "file_sha256": {"frames.jsonl": hashlib.sha256(frames.read_bytes()).hexdigest()},
                "object_tracker": {"missing_grace_s": 2},
                "regions": {"resolution": size, "reflections": [],
                            "table": [[0, 340], [700, 340], [700, 440], [0, 440]],
                            "activity": [[0, 20], [700, 20], [700, 500], [0, 500]]},
            }
            (folder / "metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
            script = Path(__file__).resolve().parents[1] / "scripts/run_events.py"
            cmd = [sys.executable, str(script), "--cache", scratch, "--output-dir", scratch]
            result = subprocess.run(cmd, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            log, = folder.glob("synthetic/*/alerts.jsonl")
            alert = json.loads(log.read_text(encoding="utf-8"))
            self.assertEqual((alert["video_id"], alert["object_track_id"], alert["episode_id"]),
                             ("synthetic", 3, 1))
            self.assertEqual((alert["placer_track_id"], alert["leave_s"], alert["alert_s"]), (8, 5, 10))
            summary = json.loads(log.with_name("summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["episodes"][0]["candidates"][0]["track_id"], 8)
            self.assertIn("association.py", summary["implementation_sha256"])
            result = subprocess.run(cmd + ["--alert-wait-s", "3"], capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            other, = set(folder.glob("synthetic/*/alerts.jsonl")) - {log}
            self.assertEqual(json.loads(other.read_text(encoding="utf-8"))["alert_s"], 8)
            self.check_comparison(folder, script.parent)
            frames.write_text("", encoding="utf-8")
            result = subprocess.run(cmd, capture_output=True, text=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("SHA-256", result.stderr)

    def check_comparison(self, folder, scripts):
        run, scores = folder / "comparison", folder / "scores"
        subprocess.run([sys.executable, scripts / "compare_events.py", "--cache", folder,
                        "--output", run], check=True, capture_output=True)
        events, boxes = folder / "events.csv", folder / "object_refs.csv"
        events.write_text("video_id,object_id,class_name,preexisting,leave_time,expected_alert_time,should_alert\n"
                          "synthetic,A,cup,0,5,10,1\n", encoding="utf-8")
        boxes.write_text("video_id,object_id,reference_frame_id,x1,y1,x2,y2\n"
                         "synthetic,A,8,420,320,460,400\n", encoding="utf-8")
        cmd = [sys.executable, scripts / "score_events.py", "--run", run, "--events", events,
               "--boxes", boxes, "--output", scores]
        subprocess.run(cmd, check=True, capture_output=True)
        with (scores / "event_metrics.csv").open() as stream:
            rows = {row["method"]: row for row in csv.DictReader(stream)}
        self.assertEqual(set(rows), {"static", "empty", "ours"})
        self.assertEqual(rows["ours"]["tp"], "1")
        self.assertEqual(float(rows["empty"]["mean_delay_s"]), 5)
        self.assertEqual(float(rows["static"]["mean_delay_s"]), 3.5)
        (run / "alerts.jsonl").write_text("", encoding="utf-8")
        result = subprocess.run(cmd, capture_output=True, text=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Changed comparison file", result.stderr)

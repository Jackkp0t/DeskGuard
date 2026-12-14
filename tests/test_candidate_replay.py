"""Paired replay must use the raw boxes and preserve the original people and clock."""
import hashlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from replay_candidates import replay
from run_perception import sha256


class CandidateReplayTests(unittest.TestCase):
    def setUp(self):
        scratch = TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)
        self.output = self.root / "out"
        self.manifest = self.root / "caches.txt"
        self.manifest.write_text(str(self.root), encoding="utf-8")
        source = self.root / "source.mp4"
        source.write_bytes(b"no decoding without appearance recovery")
        polygon = [[0, 0], [99, 0], [99, 99], [0, 99]]
        self.meta = dict(schema_version=1, video_id="demo", sample_stride=1, source_frame_count=1,
                         source_path=str(source), source_sha256=sha256(source), raw_candidates=True,
                         object_tracker={"missing_grace_s": 2, "duplicate_filter": True},
                         regions=dict(resolution=[100, 100], table=polygon, activity=polygon, reflections=[]),
                         implementation_sha256={"object_tracker.py": "previous"})
        self.persons = [{"track_id": 15, "in_activity_roi": True}]
        row = dict(video_id="demo", frame_id=0, timestamp_s=0, persons=self.persons, objects=[])
        (self.root / "frames.jsonl").write_text(json.dumps(row), encoding="utf-8")
        box = dict(class_name="book", bbox=[5, 5, 40, 40], confidence=.9)
        self.raw = dict(frame_id=0, timestamp_s=0, objects=[box, box])
        self.write_cache()

    def write_cache(self):
        (self.root / "candidates.jsonl").write_text(json.dumps(self.raw), encoding="utf-8")
        hashes = {n: sha256(self.root / n) for n in ("frames.jsonl", "candidates.jsonl")}
        key = hashlib.sha256(json.dumps(self.meta, sort_keys=True).encode()).hexdigest()
        meta = dict(self.meta, cache_key=key, frame_count=1, timestamp_fallback_frames=0, file_sha256=hashes)
        (self.root / "metadata.json").write_text(json.dumps(meta), encoding="utf-8")

    def test_fresh_tracker_per_variant(self):
        for enabled, count in [(False, 2), (True, 1)]:
            out = self.output / str(enabled)
            replay(self.manifest, out, deduplicate_objects=enabled)
            cache = Path((out / "caches.txt").read_text(encoding="utf-8").strip())
            row = json.loads((cache / "frames.jsonl").read_bytes())
            self.assertEqual(row["persons"], self.persons)
            self.assertEqual([o["track_id"] for o in row["objects"]], list(range(1, count + 1)))
            meta = json.loads((cache / "metadata.json").read_bytes())
            self.assertEqual(meta["file_sha256"]["frames.jsonl"], sha256(cache / "frames.jsonl"))
            self.assertNotIn("raw_candidates", meta)
            self.assertEqual(meta["object_tracker"].get("duplicate_filter", False), enabled)

    def test_changed_candidates_are_rejected(self):
        (self.root / "candidates.jsonl").write_bytes(b"")
        with self.assertRaisesRegex(ValueError, "candidates.jsonl"):
            replay(self.manifest, self.output)
        self.assertFalse((self.output / "caches.txt").exists())

    def test_reject_misaligned_records_even_with_matching_hashes(self):
        self.raw["timestamp_s"] = .25
        self.write_cache()
        with self.assertRaisesRegex(ValueError, "alignment"):
            replay(self.manifest, self.output)
        self.assertFalse((self.output / "caches.txt").exists())

"""Formal batch and freeze checks using temporary data; no weights or videos required."""
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from cache_event_set import BATCH, batches, select_sources
from evaluate_event_set import validate_selection, check_times


class Stream:
    def __init__(self, times):
        self.times = iter(times)

    def read(self):
        self.pts = next(self.times, None)
        return self.pts is not None, "image"

    def get(self, prop):
        return self.pts


class EventSetTests(unittest.TestCase):
    def test_final_partial_batch_and_duplicate_timestamp(self):
        chunks = list(batches(Stream(range(BATCH + 2))))
        self.assertEqual([len(images) for images, _ in chunks], [BATCH, 2])
        self.assertEqual(chunks[-1][1][-1], (BATCH+1)/1000)
        with self.assertRaises(ValueError):
            list(batches(Stream([*range(BATCH), BATCH-1])))

    def test_duplicate_requires_identical_content(self):
        with TemporaryDirectory() as directory:
            parent = Path(directory) / "fixed"
            parent.mkdir()
            for file in ("one.mp4", "copy.mp4"):
                (parent / file).write_bytes(b"test")
            groups, duplicates = {"fixed": "camera"}, {"copy": "one"}
            self.assertEqual(len(select_sources(parent.parent, groups, duplicates)), 1)
            with self.assertRaises(ValueError):
                select_sources(parent.parent, groups, {})
            (parent / "copy.mp4").write_bytes(b"different")
            with self.assertRaises(ValueError):
                select_sources(parent.parent, groups, duplicates)

    def test_missing_or_repeated_video(self):
        frozen = {"videos": {"A": "x", "B": "y", "C": "x"}}
        a = {"video_id": "A", "source_sha256": "x"}
        b = {"video_id": "B", "source_sha256": "y"}
        validate_selection([a, b], frozen, {"C": "A"})
        for items in ([a], [a, a, b], [a, dict(b, source_sha256="z")]):
            with self.assertRaises(ValueError):
                validate_selection(items, frozen, {"C": "A"})

    def test_timestamp_check_and_one_frame_alternative(self):
        event = dict(place_time="1", leave_time="2", return_time="7.01", remove_time="")
        frames = dict(place_frame="1", leave_frame="2", return_frame="4", remove_frame="")
        times = [0, 1, 2, 6.98, 7.01]
        self.assertTrue(check_times(event, frames, times, 5))
        with self.assertRaises(ValueError):
            check_times(dict(event, leave_time="2.1"), frames, times, 5)

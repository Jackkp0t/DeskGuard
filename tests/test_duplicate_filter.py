import unittest

from deskguard.event_engine import EventEngine
from deskguard.object_tracker import ObjectTracker
from deskguard.types import Detection, FrameRecord, PersonTrack


def hit(label, bbox, confidence=0.80):
    return Detection(label, bbox, confidence)


class DuplicateFilterTests(unittest.TestCase):
    def setUp(self):
        self.cup = hit("cup", (450, 450, 490, 510), 0.9)
        self.duplicate = hit("cup", (458, 450, 498, 510))
        self.tracker = ObjectTracker((1000, 800), duplicate_filter=True)

    def test_one_cup_does_not_open_two_tracks(self):
        track, = self.tracker.update([self.duplicate, self.cup], 0.0)
        self.assertEqual(track.detection, self.cup)
        again, = self.tracker.update([self.cup, self.duplicate], 0.1)
        self.assertEqual(again.track_id, track.track_id)

    def test_distinct_histories_protect_overlapping_same_class_objects(self):
        left = hit("cup", (100, 100, 200, 170))
        right = hit("cup", (140, 100, 240, 170))
        before = self.tracker.update([left, right], 0)
        closer_left = hit("cup", (116, 100, 216, 170))
        closer_right = hit("cup", (126, 100, 226, 170))
        after = self.tracker.update([closer_right, closer_left], 0.1)
        self.assertEqual([(t.track_id, t.observed) for t in after],
                         [(t.track_id, True) for t in before])
        self.assertEqual([t.detection for t in after], [closer_left, closer_right])
        for i in range(2, 31):
            tracks = self.tracker.update([closer_left, closer_right], i / 10)
            self.assertEqual([(t.track_id, t.observed) for t in tracks], [(1, True), (2, True)])

    def test_recent_pencil_track_suppresses_same_size_book_conflict(self):
        pencil = hit("pencil_case", (100, 300, 210, 400), 0.84)
        conflicting = hit("book", (101, 301, 211, 401), 0.80)
        before, = self.tracker.update([pencil], 0)
        after, = self.tracker.update([conflicting, pencil], 0.1)
        self.assertEqual(after.track_id, before.track_id)
        self.assertEqual(after.detection, pencil)

    def test_no_history_does_not_force_a_class(self):
        book = hit("book", (100, 300, 210, 400))
        pencil = hit("pencil_case", book.bbox)
        self.assertEqual(len(self.tracker.update([book, pencil], 0)), 2)

    def test_dropout_does_not_treat_stale_class_as_observed(self):
        book = hit("book", (100, 300, 210, 400))
        pencil = hit("pencil_case", book.bbox)
        self.tracker.update([book], 0)
        self.tracker.update([], 0.1)
        self.assertEqual(len(self.tracker.update([book, pencil], 0.2)), 2)

    def test_high_confidence_cross_class_box_is_kept(self):
        pencil = hit("pencil_case", (100, 300, 210, 400), 0.70)
        book = hit("book", pencil.bbox, 0.95)
        self.tracker.update([pencil], 0)
        self.assertEqual(len(self.tracker.update([pencil, book], 0.1)), 2)

    def test_nested_phone_and_book_remain_separate(self):
        book = hit("book", (100, 300, 250, 400))
        phone = hit("cell_phone", (125, 310, 220, 379))
        self.tracker.update([book], 0)
        tracks = self.tracker.update([book, phone], 0.1)
        self.assertEqual([track.detection for track in tracks], [book, phone])

    def test_single_cup_has_one_alert_with_filter(self):
        counts = []
        for enabled in (False, True):
            tracker = ObjectTracker((1000, 800), duplicate_filter=enabled)
            engine = EventEngine((1000, 800), on_table=lambda det: det.bbox[1] >= 400)
            alerts = []
            for i in range(16):
                t = (7 + i) / 2
                x = 400 if t < 5 else 750
                body = hit("person", (x, 100, x + 150, 600), 0.90)
                persons = [PersonTrack(1, body, True, t, t < 5)]
                tracks = tracker.update([self.cup, self.duplicate], t)
                alerts.extend(engine.update(FrameRecord("synthetic_duplicate", i, t, persons, tracks)))
            counts.append(len(alerts))
        self.assertEqual(counts, [2, 1])

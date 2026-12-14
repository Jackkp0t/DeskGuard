import json
import sys
import unittest
from dataclasses import asdict
from pathlib import Path

import numpy as np

from deskguard.baselines import Comparison
from deskguard.event_engine import EventEngine
from deskguard.object_tracker import ObjectTracker
from deskguard.types import Detection, FrameRecord, PersonTrack

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from run_events import read_record


SIZE = (400, 300)
BOOK = (110, 150, 210, 220)


def hit(label="book", box=BOOK, confidence=.85):
    return Detection(label, box, confidence)


def image(color):
    frame = np.zeros((300, 400, 3), dtype=np.uint8)
    frame[145:225, 105:215] = color
    return frame


def on_table(detection):
    return detection.bbox[1] >= 145


def person(t, inside, pid=1):
    x = 110 if inside else 320
    return PersonTrack(pid, hit("person", (x, 10, x + 75, 240)), True, t, inside)


class RecoveryTests(unittest.TestCase):
    def setUp(self):
        self.tracker = ObjectTracker(SIZE, dormant_s=5.0, on_table=on_table)
        self.red = image((10, 30, 230))
        self.blue = image((230, 30, 10))

    def replay_exit(self, recovery, *, disappears=False, returns_at=None):
        engine = EventEngine(SIZE, on_table)
        alerts = []
        for i in range(7, 32):
            t = i / 2
            people = [] if disappears and t > 6 else [person(t, t < 5 or t == returns_at)]
            items = [] if 6 < t < recovery else [hit()]
            tracks = self.tracker.update(items, t, frame=self.red)
            alerts.extend(engine.update(FrameRecord("dev", i, t, people, tracks)))
        return [(a.leave_s, a.alert_s) for a in alerts]

    def test_pending_recovery_keeps_original_deadline(self):
        self.assertEqual(self.replay_exit(9.5), [(5, 10)])

    def test_confirmed_exit_survives_placer_disappearance(self):
        self.assertEqual(self.replay_exit(9.5, disappears=True), [(5, 10)])

    def test_overdue_alert_waits_for_visible_recovery(self):
        self.assertEqual(self.replay_exit(11), [(5, 11)])

    def test_return_while_missing_cancels_old_deadline(self):
        self.assertEqual(self.replay_exit(10, returns_at=8.5), [(9, 14)])

    def test_return_after_entering_missing_restarts_wait_on_next_exit(self):
        self.assertEqual(self.replay_exit(10, returns_at=9), [(9.5, 14.5)])

    def test_return_at_recovery_precedes_overdue_alert(self):
        self.assertEqual(self.replay_exit(10, returns_at=10), [(10.5, 15.5)])

    def test_occlusion_after_alert_does_not_fire_again(self):
        engine = EventEngine(SIZE, on_table)
        alerts = []
        for i in range(7, 41):
            t = i / 2
            items = [] if 10 < t < 14 else [hit()]
            tracks = self.tracker.update(items, t, frame=self.red)
            alerts.extend(engine.update(FrameRecord("dev", i, t, [person(t, t < 5)], tracks)))
        self.assertEqual([a.alert_s for a in alerts], [10])
        self.assertEqual(engine.episodes[1].state, "ALERT")

    def test_reappearing_original_retains_id_and_preexisting_state(self):
        engine = EventEngine(SIZE, on_table)
        for i, t in enumerate((0.0, .6, 3.2, 4.0)):
            tracks = self.tracker.update([hit()] if t != 3.2 else [], t, frame=self.red)
            frame = FrameRecord("dev", i, t, [], tracks)
            self.assertFalse(engine.update(read_record(json.dumps(asdict(frame)))))
        recovered, = tracks
        self.assertTrue(recovered.recovered_from_occlusion)
        self.assertEqual(len(engine.episodes), 1)
        self.assertEqual(engine.episodes[recovered.track_id].state, "PREEXISTING")

    def test_different_appearance_gets_new_id(self):
        original, = self.tracker.update([hit()], 0.0, frame=self.red)
        new, = self.tracker.update([hit()], 3.0, frame=self.blue)
        self.assertNotEqual(original.track_id, new.track_id)

    def test_removed_item_does_not_restore_original_episode(self):
        engine = EventEngine(SIZE, on_table)
        carried = hit(box=(110, 135, 210, 205))
        for i, (t, item) in enumerate(((0.0, hit()), (.6, hit()), (1.0, carried),
                                       (1.3, carried), (4.0, hit()))):
            tracks = self.tracker.update([item], t, frame=self.red)
            engine.update(FrameRecord("dev", i, t, [], tracks))
        self.assertEqual(engine.episodes[1].state, "REMOVED")
        self.assertEqual(engine.episodes[2].state, "NEW")

    def test_two_indistinguishable_matches_are_rejected(self):
        original, = self.tracker.update([hit()], 0.0, frame=self.red)
        choices = [hit(box=(109, 150, 208, 220)), hit(box=(112, 150, 211, 220))]
        self.assertNotIn(original.track_id, {t.track_id for t in self.tracker.update(choices, 3.0, frame=self.red)})

    def test_dormant_memory_expires(self):
        original, = self.tracker.update([hit()], 0.0, frame=self.red)
        new, = self.tracker.update([hit()], 5.01, frame=self.red)
        self.assertNotEqual(original.track_id, new.track_id)


class FusionTests(unittest.TestCase):
    def setUp(self):
        self.tracker = ObjectTracker(SIZE, class_fusion=True)

    def test_baseline_category_is_independent_of_earlier_placer_alert(self):
        comparison = Comparison(EventEngine(SIZE, on_table), lambda box: True)
        alerts = []
        for i in range(7, 28):
            t = i / 2
            people = [person(t, t < 5)] if t <= 6 else []
            if 5 <= t <= 8:
                people.append(person(t, True, pid=2))
            tracks = self.tracker.update([hit("book" if t <= 10 else "pencil_case")], t)
            alerts.extend(comparison.update(FrameRecord("dev", i, t, people, tracks)))
        self.assertEqual([(a["method"], a["class_name"]) for a in alerts],
                         [("static", "book"), ("ours", "book"), ("empty", "pencil_case")])

    def test_alternating_book_and_pencil_retains_one_id(self):
        labels = ["pencil_case", "pencil_case", "book", "pencil_case", "book"]
        tracks = [self.tracker.update([hit(label)], t / 10)[0] for t, label in enumerate(labels)]
        self.assertEqual({track.track_id for track in tracks}, {1})
        self.assertEqual([track.detection.class_name for track in tracks], ["pencil_case"] * len(labels))

    def test_repeated_correct_evidence_updates_episode_before_alert(self):
        engine = EventEngine(SIZE, on_table)
        for i, label in enumerate(["book", "pencil_case", "pencil_case", "pencil_case"]):
            time = i / 3
            tracks = self.tracker.update([hit(label)], time)
            engine.update(FrameRecord("dev", i, time, [], tracks))
        self.assertEqual(len(engine.episodes), 1)
        self.assertEqual(engine.episodes[1].class_name, "pencil_case")

    def test_same_class_claim_precedes_cross_class_neighbor(self):
        neighbor = (170, 150, 265, 220)
        tracks = self.tracker.update([hit(), hit("pencil_case", neighbor)], 0.0)
        origins = {t.detection.class_name: t.track_id for t in tracks}
        tracks = self.tracker.update([hit("pencil_case", neighbor), hit()], .2)
        self.assertEqual({t.detection.class_name: t.track_id for t in tracks}, origins)

    def test_fusion_never_invents_pencil_class(self):
        for i in range(8):
            track, = self.tracker.update([hit()], i * .2)
            self.assertEqual(track.detection.class_name, "book")

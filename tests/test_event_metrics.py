from dataclasses import replace
import unittest

from deskguard.event_metrics import Reference, map_episodes, evaluate, reference_from_rows


class MetricTests(unittest.TestCase):
    def setUp(self):
        self.ref = Reference("v", "human", 1, "cup", 12, (0, 0, 20, 20), True, 5, 10)
        self.box = dict(video_id="v", object_track_id=7, episode_id=2, class_name="cup",
                        frame_id=12, bbox=[0, 0, 20, 20])
        self.alert = dict(self.box, method="ours", alert_s=10)
        self.mapping = map_episodes([self.ref], [self.box], .5)

    def score(self, alerts, ref=None):
        return evaluate("ours", [ref or self.ref], self.mapping, alerts, early_s=2, late_s=2)

    def test_early_late_duplicate_wrong_track_and_boundary(self):
        preds = [dict(self.alert, alert_s=t) for t in (7.99, 8, 12, 12.01)]
        preds.extend([dict(self.alert, episode_id=1), dict(self.alert, class_name="book"),
                      dict(self.alert, method="empty")])
        result, details = self.score(preds)
        self.assertEqual((result["tp"], result["fp"], result["fn"]), (1, 5, 0))
        self.assertEqual(result["mean_delay_s"], 3)
        self.assertEqual(len(details), 6)
        self.assertEqual(self.score([dict(self.alert, alert_s=12)])[0]["tp"], 1)

    def test_late_only_counts_both_errors_and_rejection_is_miss(self):
        result, details = self.score([dict(self.alert, alert_s=13)])
        self.assertEqual((result["tp"], result["fp"], result["fn"]), (0, 1, 1))
        self.assertIsNone(result["mean_delay_s"])
        self.assertEqual(details[0]["reason"], "late")
        self.assertEqual(self.score([])[0]["fn"], 1)

    def test_mapping_requires_same_frame_class_video_and_unique_episode(self):
        refs = [self.ref, replace(self.ref, object_id="B", bbox=(1, 1, 20, 20))]
        for change in (dict(frame_id=11), dict(video_id="other"), dict(class_name="book"),
                       dict(bbox=[100, 100, 110, 110])):
            self.assertFalse(map_episodes(refs, [dict(self.box, **change)], .5))
        self.assertEqual(len(map_episodes(refs, [self.box], .5)), 1)
        result, _ = evaluate("ours", refs, self.mapping, [self.alert], early_s=2, late_s=2)
        self.assertEqual((result["tp"], result["fn"]), (1, 1))

    def test_negative_and_truncated(self):
        negative = replace(self.ref, positive=False, expected_s=None)
        self.assertEqual(self.score([self.alert], negative)[0]["fp"], 1)
        event = dict(video_id="v", object_id="human", class_name="cup", preexisting="0",
                     should_alert="1", leave_time="5", expected_alert_time="10")
        box = dict(reference_frame_id="12", x1="0", y1="0", x2="20", y2="20")
        ref = reference_from_rows(event, box, last_s=9.99, wait=5)
        self.assertIsNone(ref.positive)
        result, _ = self.score([dict(self.alert, alert_s=9)], ref)
        self.assertEqual((result["tp"], result["fp"], result["fn"], result["undetermined"]), (0,0,0,1))
        with self.assertRaises(ValueError):
            reference_from_rows(event, box, last_s=15, wait=3)

    def test_cancelled_before_truncated_end_remains_negative(self):
        event = dict(video_id="v", object_id="human", class_name="cup", preexisting="0",
                     should_alert="0", leave_time="5", return_time="7")
        box = dict(reference_frame_id="12", x1="0", y1="0", x2="20", y2="20")
        self.assertIs(reference_from_rows(event, box, last_s=8, wait=5).positive, False)
        for change in (dict(leave_time="12"), dict(preexisting=""), dict(return_time="4"),
                       dict(should_alert="1", expected_alert_time="10")):
            with self.assertRaises(ValueError):
                reference_from_rows(dict(event, **change), box, last_s=8, wait=5)

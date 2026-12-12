import unittest

from deskguard.event_engine import EventConfig, EventEngine
from deskguard.types import Detection, FrameRecord, PersonTrack, Track


def engine():
    return EventEngine((1000, 800), on_table=lambda det: det.bbox[1] >= 400)


def person(t, inside=True, x=400, pid=1, observed=True):
    return PersonTrack(pid, Detection("person", (x, 100, x + 150, 600), 0.9), observed, t, inside)


def cup(t, oid=1, x=450, y=450, observed=True):
    return Track(oid, Detection("cup", (x, y, x + 40, y + 60), 0.8), observed, t)


class EventTests(unittest.TestCase):
    def setUp(self):
        self.engine = engine()

    def step(self, t, inside=True, *, people=None, items=None, video="A"):
        if people is None:
            people = [] if inside is None else [person(t, inside)]
        frame = FrameRecord(video, round(t * 100), t, people, [cup(t)] if items is None else items)
        return self.engine.update(frame)

    @property
    def item(self):
        return self.engine.episodes[1]

    def placed(self):
        self.step(3.5)
        self.assertEqual(self.item.state, "NEW")
        self.step(4)
        self.assertEqual(self.item.state, "ATTENDED")
        self.assertEqual(self.item.placer_track_id, 1)

    def pending(self):
        self.placed()
        self.step(5, False)
        self.step(5.99, False)
        self.assertEqual(self.item.state, "ATTENDED")
        self.step(6, False)
        self.assertEqual(self.item.state, "PENDING")

    def test_initial_item_stabilizes_across_boundary(self):
        self.step(2.8)
        self.step(3.4)
        self.assertEqual(self.item.state, "PREEXISTING")
        for t in (4, 5, 9):
            self.assertFalse(self.step(t, False))

    def test_wait_from_first_exit_and_alert_once(self):
        self.pending()
        self.assertFalse(self.step(9.99, None))
        alert, = self.step(10, None)
        self.assertEqual((alert.leave_s, alert.alert_s, alert.object_track_id), (5, 10, 1))
        self.assertFalse(self.step(11))
        self.assertEqual(self.item.state, "ALERT")

    def test_return_then_second_departure(self):
        self.pending()
        self.step(9.9)
        self.assertIsNone(self.item.leave_s)
        self.assertFalse(self.step(10, False))
        self.step(11, False)
        self.assertEqual(self.step(15, False)[0].leave_s, 10)

    def test_no_exit_on_absence_or_unobserved_tracks(self):
        self.placed()
        for t in (5, 6, 12):
            self.assertFalse(self.step(t, people=[person(t, False, observed=False)]))
        self.assertFalse(self.step(13, None))
        self.assertIsNone(self.item.leave_s)
        self.assertEqual(self.item.state, "UNKNOWN")
        self.step(14)
        self.assertEqual(self.item.state, "ATTENDED")

    def test_sampling_rate_does_not_change_video_deadline(self):
        for stride in (1, 5, 10):
            self.engine = engine()
            alerts = []
            for i in range(70, 211, stride):
                alerts.extend(self.step(i / 20, i < 100))
            self.assertEqual([alert.alert_s for alert in alerts], [10.0])

    def test_exit_during_stabilization_is_not_lost(self):
        self.step(4)
        self.step(4.25, False)
        self.step(4.5, False)
        self.step(5.25, False)
        self.assertEqual(self.item.leave_s, 4.25)

    def test_return_exactly_at_deadline_cancels(self):
        self.pending()
        self.assertFalse(self.step(10))
        self.assertEqual(self.item.state, "ATTENDED")

    def test_post_alert_removal_keeps_history(self):
        self.pending()
        self.step(10, None)
        self.step(10.5, items=[cup(10.5, y=350)])
        self.step(11, items=[cup(11, y=340)])
        self.assertEqual((self.item.state, self.item.outcome), ("REMOVED", "alerted"))
        self.assertEqual(self.item.alert_s, 10)

    def test_unconfirmed_exit_interrupted(self):
        self.placed()
        self.step(5, False)
        self.step(5.6, None)
        self.assertFalse(self.step(10, False))
        self.assertEqual(self.item.state, "ATTENDED")

    def test_visible_crossing_then_outward_movement_to_image_edge(self):
        self.placed()
        self.step(5, people=[person(5, False, 120)])
        self.step(5.3, people=[person(5.3, False, 0)])
        self.step(6, None)
        self.assertEqual(self.item.state, "PENDING")
        self.assertEqual(self.item.leave_s, 5)

    def test_missing_at_deadline_and_recovery(self):
        self.pending()
        self.step(9.7, None)
        self.assertFalse(self.step(10, None, items=[cup(9.7, observed=False)]))
        self.assertEqual(self.item.state, "PENDING")
        self.assertEqual(self.step(10.2, None)[0].episode_id, 1)

    def test_lost_object_unknown_not_removed(self):
        self.pending()
        self.assertFalse(self.step(10, None, items=[]))
        self.assertEqual(self.item.state, "MISSING")
        self.assertEqual(self.item.outcome, "undetermined")

    def test_removal_wins_over_deadline_and_replacement_starts_new_episode(self):
        self.pending()
        self.step(9.7, None, items=[cup(9.7, y=350)])
        self.assertFalse(self.step(10, items=[cup(10, y=340)]))
        self.assertEqual(self.item.state, "REMOVED")
        self.step(10.1)
        self.step(10.7)
        self.assertEqual((self.item.episode_id, self.item.state), (2, "ATTENDED"))

    def test_moving_or_interrupted_not_stable(self):
        self.step(4)
        self.step(4.6, items=[cup(4.6, x=520)])
        self.step(4.8, items=[])
        self.step(5.2)
        self.assertEqual(self.item.state, "NEW")

    def test_no_candidate_far_candidate_or_multiple_rejected(self):
        for people in ([], [person(4, x=0)], [person(4), person(4, pid=2)]):
            self.engine = engine()
            self.step(4, people=people)
            self.step(4.5, people=people)
            self.assertEqual(self.item.state, "UNKNOWN")
            self.assertIsNone(self.item.placer_track_id)

    def test_two_objects_and_present_person(self):
        for t in (0, 1, 4, 5, 11):
            self.assertFalse(self.step(t, items=[cup(t)] + ([cup(t, 2, x=540)] if t >= 4 else [])))
        self.assertEqual([e.state for e in self.engine.episodes.values()], ["PREEXISTING", "ATTENDED"])

    def test_approach_beats_stationary_bystander_and_locks_until_alert(self):
        # Both boxes cover the cup at placement. Only P2 approached.
        for t, x in [(1, 800), (3, 650), (4, 420), (4.5, 450)]:
            self.step(t, people=[person(t), person(t, x=x, pid=2)],
                      items=[] if t < 4 else [cup(t)])
        self.assertEqual(self.item.placer_track_id, 2)
        winner, other = self.item.candidates
        self.assertEqual((winner.track_id, winner.activity_s, winner.motion), (2, 4, 1))
        self.assertAlmostEqual(winner.score, 1)
        self.assertIsNone(other.activity_s)
        self.assertAlmostEqual(self.item.score_margin, 0.6)
        for t in (5, 6):
            self.assertFalse(self.step(t, people=[person(t), person(t, False, 850, 2)]))
        self.assertEqual(self.item.state, "PENDING")
        alert, = self.step(10)  # P1 stays.
        self.assertEqual((alert.placer_track_id, alert.leave_s, alert.alert_s), (2, 5, 10))
        self.assertFalse(self.step(11))

    def test_close_scores_are_rejected_even_with_strong_evidence(self):
        self.step(2, people=[person(2, x=750), person(2, x=750, pid=2)], items=[])
        self.step(4, people=[person(4), person(4, x=500, pid=2)])
        self.step(4.5)  # Later disappearance must not break the tie.
        self.assertEqual((self.item.state, self.item.reason), ("UNKNOWN", "ambiguous"))
        self.assertIsNone(self.item.placer_track_id)
        self.assertGreater(self.item.association_score, 0.9)
        self.assertTrue(0 < self.item.score_margin < 0.1)
        for t in (5, 6, 10):
            self.assertFalse(self.step(t, False))

    def test_no_motion_evidence_cannot_force_multi_candidate_binding(self):
        self.step(4, people=[person(4), person(4, x=900, pid=2)])
        self.step(4.5)
        self.assertEqual(self.item.reason, "low_score")
        self.assertAlmostEqual(self.item.association_score, 0.4)
        self.assertIsNone(self.item.candidates[0].motion)
        self.assertIsNone(self.item.placer_track_id)

    def test_only_observed_people_inside_roi_before_placement_count(self):
        self.step(0.99, people=[person(0.99, pid=2)], items=[])
        self.step(4, people=[person(4), person(4, False, pid=2), person(4, pid=3, observed=False)])
        self.step(4.6, people=[person(4.6), person(4.6, pid=4)])
        self.assertEqual([c.track_id for c in self.item.candidates], [1])
        self.assertIsNone(self.item.score_margin)
        self.assertEqual(self.item.placer_track_id, 1)

    def test_window_boundary_survives_late_stability_confirmation(self):
        self.step(1, people=[person(1, x=800)], items=[])
        for t in (4, 4.7):
            self.step(t, people=[person(t), person(t, pid=2)])
        self.assertEqual(self.item.placer_track_id, 1)

    def test_recent_approach_wins_when_space_and_motion_are_equal(self):
        self.step(1, people=[person(1, x=800), person(1, x=800, pid=2)], items=[])
        self.step(2, people=[person(2), person(2, x=800, pid=2)], items=[])
        for t in (4, 4.5):
            self.step(t, people=[person(t), person(t, pid=2)])
        recent, early = self.item.candidates
        self.assertEqual((recent.space, recent.motion), (early.space, early.motion))
        self.assertEqual((recent.activity_s, early.activity_s), (4, 2))
        self.assertAlmostEqual(self.item.score_margin, 0.35 * 2 / 3)
        self.assertEqual(self.item.placer_track_id, 2)

    def test_person_approaching_only_after_placement_is_not_selected(self):
        self.step(2, people=[person(2, x=850), person(2, pid=2)], items=[])
        self.step(4, people=[person(4, x=850), person(4, pid=2)])
        self.step(4.5, people=[person(4), person(4, pid=2)])
        self.assertEqual(self.item.association_reason, "low_score")
        self.assertIsNone(self.item.placer_track_id)

    def test_two_placers_independent_departure_and_return(self):
        self.step(2, people=[person(2, x=50), person(2, x=900, pid=2)], items=[])
        for t in (4, 4.5, 5, 6, 9, 10):
            alerts = self.step(t, people=[person(t, t < 5 or t >= 9), person(t, t < 5, 680, 2)],
                               items=[cup(t), cup(t, 2, 720)])
        self.assertEqual(self.item.state, "ATTENDED")
        self.assertEqual([(a.object_track_id, a.placer_track_id) for a in alerts], [(2, 2)])

    def test_invalid_association_parameters(self):
        for options in (dict(min_margin=1.01), dict(motion_fraction=0),
                        dict(space_weight=0.7), dict(time_weight=float("nan"))):
            with self.assertRaises(ValueError):
                EventConfig(**options)

    def test_incomplete_window_is_undetermined(self):
        self.pending()
        self.step(9.9, None)
        self.assertEqual(self.item.outcome, "undetermined")

    def test_video_isolation_and_invalid_time(self):
        self.pending()
        self.step(0, video="B")
        self.assertEqual(self.item.state, "NEW")
        for t in (0, -1):
            with self.assertRaises(ValueError):
                self.step(t, video="B")
        with self.assertRaises(ValueError):
            EventConfig(alert_wait_s=0)

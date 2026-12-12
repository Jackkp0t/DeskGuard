import unittest

from deskguard.baselines import Comparison
from deskguard.event_engine import EventEngine
from deskguard.types import Detection, FrameRecord, PersonTrack, Track


class BaselineTests(unittest.TestCase):
    def setUp(self):
        self.replay = Comparison(EventEngine((1000, 800), lambda d: d.bbox[1] > 400),
                                 lambda box: True)

    def step(self, t, people=(), observed=True, x=450, y=450, video="v", untracked=False):
        body = Detection("person", (400, 0, 550, 600), .9)
        tracks = [PersonTrack(pid, body, True, t, inside) for pid, inside in people]
        obj = Track(8, Detection("cup", (x, y, x+40, y+60), .8), observed, t)
        frame = FrameRecord(video, round(t*10), t, tracks, [obj],
                            untracked_persons=[body] if untracked else [])
        return [a["method"] for a in self.replay.update(frame)]

    def test_unknown_does_not_block_baselines_and_untracked_person_resets_empty(self):
        self.step(4)
        self.step(4.5)
        self.assertEqual(self.step(9, untracked=True), ["static"])
        self.step(10)
        self.assertEqual(self.step(15), ["empty"])
        self.assertFalse(self.step(16))
        self.assertFalse(self.step(4, video="new"))
        self.step(4.5, video="new")
        self.assertEqual(self.step(9, video="new"), ["static", "empty"])

    def test_bystander_blocks_only_empty(self):
        self.step(4, [(1, True)])
        self.step(4.5, [(1, True)])
        for t in (5, 6):
            self.step(t, [(1, False), (2, True)])
        self.assertEqual(self.step(9, [(2, True)]), ["static"])
        self.assertEqual(self.step(10, [(2, True)]), ["ours"])

    def test_preexisting_and_removal(self):
        for t in (0, 1, 7):
            self.assertFalse(self.step(t))
        self.step(8, y=300)
        self.step(8.5, y=300)
        self.step(9)
        self.step(10)
        self.assertFalse(self.step(14, y=300))
        self.assertFalse(self.step(15, y=300))
        self.step(16)
        self.step(17)
        self.assertEqual(self.step(21), ["static", "empty"])

    def test_visibility_and_movement(self):
        self.step(4)
        self.step(4.5)
        self.step(8.5, x=500)
        self.assertFalse(self.step(9, observed=False))
        self.assertEqual(self.step(9.5, x=500), ["empty"])
        self.assertEqual(self.step(13.5, x=500), ["static"])

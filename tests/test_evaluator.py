import unittest

from deskguard.evaluator import counts, match_boxes, metrics
from deskguard.types import Detection


class DetectionTests(unittest.TestCase):
    def test_one_to_one_confidence_order_and_wrong_class(self):
        truth = Detection("book", (0, 0, 10, 10), 1)
        detections = [Detection("book", truth.bbox, .4), Detection("book", (0, 0, 5, 10), .9),
                      Detection("cup", truth.bbox, .95)]
        matches = match_boxes([truth], detections, .5)
        self.assertEqual(matches, {1: (0, .5)})
        self.assertEqual(counts([truth], detections, matches, "book"), (1, 1, 0))
        self.assertEqual(counts([truth], detections, matches, "cup"), (0, 1, 0))

    def test_empty_and_missed(self):
        det = Detection("book", (0, 0, 10, 10), 1)
        self.assertEqual(counts([], [det], {}, "book"), (0, 1, 0))
        self.assertEqual(counts([det], [], {}, "book"), (0, 0, 1))
        self.assertEqual(metrics(0, 0, 0), (None, None, None))
        self.assertEqual(metrics(0, 0, 1), (None, 0, 0))
        self.assertEqual(metrics(1, 1, 2), (.5, 1/3, .4))

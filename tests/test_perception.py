import unittest

from deskguard.object_tracker import ObjectTracker
from deskguard.roi import Regions, restore_box
from deskguard.types import Detection


def detected(name, bounds, confidence=0.9):
    return Detection(name, bounds, confidence)


class ObjectTrackerTests(unittest.TestCase):
    def setUp(self):
        self.tracker = ObjectTracker((1920, 1080), missing_grace_s=2.0)
        self.book = detected("book", (435, 585, 580, 650))

    def test_short_miss_keeps_id_and_last_observation(self):
        original, = self.tracker.update([self.book], 0.0)
        missing, = self.tracker.update([], 0.8)
        shifted = detected("book", (448, 584, 590, 650))
        recovered, = self.tracker.update([shifted], 1.5)
        self.assertFalse(missing.observed)
        self.assertEqual(missing.last_seen_s, 0.0)
        self.assertEqual(missing.detection, self.book)
        self.assertTrue(recovered.observed)
        self.assertEqual(recovered.last_seen_s, 1.5)
        self.assertEqual(original.track_id, recovered.track_id)

    def test_long_gap_expires_even_without_an_intermediate_frame(self):
        original, = self.tracker.update([self.book], 0.0)
        replacement, = self.tracker.update([self.book], 2.1)
        self.assertNotEqual(original.track_id, replacement.track_id)
        self.assertEqual(self.tracker.update([], 4.2), [])

    def test_same_class_instances_keep_distinct_ids(self):
        other = detected("book", (640, 585, 786, 650))
        start = self.tracker.update([self.book, other], 0.0)
        next_frame = self.tracker.update([other, self.book], 0.1)
        self.assertEqual(next_frame, [type(track)(track.track_id, track.detection, True, 0.1) for track in start])
        self.assertEqual(len({track.track_id for track in next_frame}), 2)

    def test_different_classes_and_far_observations_do_not_take_over(self):
        original, = self.tracker.update([self.book], 0.0)
        far = detected("book", (1100, 585, 1245, 650))
        phone = detected("cell_phone", self.book.bbox)
        pending, found_far, found_phone = self.tracker.update([far, phone], 0.1)
        self.assertEqual(pending.track_id, original.track_id)
        self.assertFalse(pending.observed)
        self.assertEqual([found_far.detection, found_phone.detection], [far, phone])

    def test_new_video_has_independent_state(self):
        self.tracker.update([self.book], 15.0)
        other_video = ObjectTracker((1920, 1080), missing_grace_s=2.0)
        self.assertEqual(other_video.update([], 0.0), [])
        first, = other_video.update([self.book], 0.1)
        self.assertEqual(first.track_id, 1)


class RegionTests(unittest.TestCase):
    def setUp(self):
        self.regions = Regions(
            (1920, 1080),
            table=((0, 600), (1350, 575), (1460, 645), (0, 683)),
            activity=((0, 230), (1490, 220), (1525, 600), (0, 700)),
            reflections=(((1560, 0), (1919, 0), (1919, 570), (1525, 425)),),
        )

    def test_table_uses_cup_base_and_flat_object_center(self):
        self.assertTrue(self.regions.on_table(detected("cup", (540, 440, 600, 647))))
        self.assertTrue(self.regions.on_table(detected("book", (410, 590, 580, 650))))
        self.assertFalse(self.regions.on_table(detected("book", (410, 525, 580, 550))))

    def test_activity_uses_torso_and_allows_observing_exit(self):
        self.assertTrue(self.regions.in_activity((435, 210, 610, 960)))
        self.assertFalse(self.regions.in_activity((1550, 40, 1919, 1050)))

    def test_reflection_filter_keeps_full_height_exit(self):
        glass = detected("person", (1616, 48, 1919, 490), 0.7)
        exiting = detected("person", (1516, 14, 1919, 1068), 0.35)
        keep, rejected = self.regions.filter_people([glass, exiting])
        self.assertEqual(keep, [exiting])
        self.assertEqual(rejected, [(glass, "window_reflection")])

    def test_filter_discards_window_shadow_and_duplicate_boxes(self):
        person = detected("person", (1303, 3, 1750, 1067), 0.83)
        shadow = detected("person", (1539, 208, 1915, 1066), 0.49)
        seated = detected("person", (343, 264, 721, 632), 0.86)
        duplicate = detected("person", (338, 266, 724, 997), 0.26)
        keep, rejected = self.regions.filter_people([shadow, person, duplicate, seated])
        self.assertCountEqual(keep, [person, seated])
        self.assertCountEqual(rejected, [(shadow, "window_reflection"), (duplicate, "duplicate_person")])

    def test_broad_window_shadow_can_overlap_a_person_in_front_of_glass(self):
        entering = detected("person", (1350, 1, 1732, 1065), 0.85)
        reflection = detected("person", (1554, 229, 1919, 1064), 0.27)
        keep, rejected = self.regions.filter_people([entering, reflection])
        self.assertEqual(keep, [entering])
        self.assertEqual(rejected, [(reflection, "window_reflection")])

    def test_crop_coordinates_return_to_original_image(self):
        self.assertEqual(self.regions.crop_bounds(80), (0, 495, 1541, 764))
        self.assertEqual(restore_box((10, 15, 90, 65), (110, 495, 1541, 764)), (120, 510, 200, 560))


if __name__ == "__main__":
    unittest.main()

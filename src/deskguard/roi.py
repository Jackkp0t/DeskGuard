import cv2
import numpy as np

from .types import Box


def center(box: Box) -> tuple[float, float]:
    x1, y1, x2, y2 = box
    return (x1 + x2) / 2, (y1 + y2) / 2


def box_area(box: Box) -> float:
    x1, y1, x2, y2 = box
    return (x2 - x1) * (y2 - y1)


def intersection(first: Box, second: Box) -> float:
    return max(0.0, min(first[2], second[2]) - max(first[0], second[0])) * max(
        0.0, min(first[3], second[3]) - max(first[1], second[1])
    )


def restore_box(box: Box, crop: tuple[int, int, int, int]) -> Box:
    x, y, _, _ = crop
    x1, y1, x2, y2 = box
    return x1 + x, y1 + y, x2 + x, y2 + y


def _contour(points, resolution):
    array = np.asarray(points, dtype=np.float32)
    if array.ndim != 2 or array.shape[1] != 2 or len(array) < 3:
        raise ValueError("An ROI must contain at least three 2D vertices")
    if (not np.isfinite(array).all() or (array < 0).any()
            or (array >= np.asarray(resolution)).any() or not cv2.isContourConvex(array)):
        raise ValueError("An ROI must be convex and within the configured resolution")
    return array


def _inside(contour, point):
    return cv2.pointPolygonTest(contour, point, False) >= 0


def _window_coverage(box: Box, polygon) -> float:
    x1, y1, x2, y2 = box
    corners = np.array(((x1, y1), (x2, y1), (x2, y2), (x1, y2)), dtype=np.float32)
    area, _ = cv2.intersectConvexConvex(polygon, corners)
    return area / box_area(box)


def _upper_anchor(box: Box) -> tuple[float, float]:
    return center(box)[0], box[1] + 0.20 * (box[3] - box[1])


class Regions:
    """Calibrated original-image polygons for a single fixed view."""

    def __init__(self, resolution, table, activity, reflections):
        self.resolution = tuple(resolution)
        self.table = _contour(table, self.resolution)
        self.activity = _contour(activity, self.resolution)
        self.reflections = tuple(_contour(points, self.resolution) for points in reflections)

    def on_table(self, detection):
        bbox = detection.bbox
        x, y = center(bbox)
        if detection.class_name == "cup":
            y = bbox[3] - 0.05 * (bbox[3] - bbox[1])
        return _inside(self.table, (x, y))

    def in_activity(self, bbox: Box) -> bool:
        x = center(bbox)[0]
        y = bbox[1] + (bbox[3] - bbox[1]) * 0.55
        return _inside(self.activity, (x, y))

    def crop_bounds(self, padding: int) -> tuple[int, int, int, int]:
        x, y, width, height = cv2.boundingRect(self.table)
        return (max(0, x - padding), max(0, y - padding),
                min(self.resolution[0], x + width + padding), min(self.resolution[1], y + height + padding))

    def filter_people(self, detections):
        keep, rejected = [], []
        for detection in sorted(detections, key=lambda hit: hit.confidence, reverse=True):
            box = detection.bbox
            windows = [pane for pane in self.reflections if _inside(pane, _upper_anchor(box))]
            if any(_window_coverage(box, pane) >= 0.60 for pane in windows):
                rejected.append((detection, "window_reflection"))
                continue
            reason = self._overlapping_person_reason(box, keep, windows)
            if reason:
                rejected.append((detection, reason))
            else:
                keep.append(detection)
        return keep, rejected

    @staticmethod
    def _overlapping_person_reason(box, keep, windows):
        x = center(box)[0]
        width, height = box[2] - box[0], box[3] - box[1]
        for person in keep:
            other = person.bbox
            overlap = intersection(box, other) / min(box_area(box), box_area(other))
            other_width, other_height = other[2] - other[0], other[3] - other[1]
            other_x = center(other)[0]
            if (overlap >= 0.85 and abs(x - other_x) <= 0.18 * min(width, other_width)
                    and abs(box[1] - other[1]) <= 0.22 * min(height, other_height)):
                return "duplicate_person"
            # Some reflected boxes extend below the pane. Discard one only when
            # a stronger, taller box to its left overlaps it and shares its base.
            if (windows and overlap >= 0.40 and x - other_x >= 0.30 * other_width
                    and box[1] - other[1] >= 0.12 * other_height
                    and abs(box[3] - other[3]) <= 0.12 * other_height):
                return "window_reflection"
        return None

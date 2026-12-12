"""One-to-one, class-aware evaluation independent of detector runtimes."""
from .roi import box_area, intersection
from .types import Box, Detection


def iou(a: Box, b: Box) -> float:
    overlap = intersection(a, b)
    return overlap / (box_area(a) + box_area(b) - overlap)


def match_boxes(truth: list[Detection], predictions: list[Detection],
                threshold: float) -> dict[int, tuple[int, float]]:
    if not 0 < threshold <= 1:
        raise ValueError("Invalid IoU threshold")
    used, matches = set(), {}
    for i in sorted(range(len(predictions)), key=lambda k: -predictions[k].confidence):
        pred = predictions[i]
        options = ((j, iou(obj.bbox, pred.bbox)) for j, obj in enumerate(truth)
                   if j not in used and obj.class_name == pred.class_name)
        j, score = max(options, key=lambda pair: pair[1], default=(None, 0))
        if score >= threshold:
            used.add(j)
            matches[i] = j, score
    return matches


def counts(truth, predictions, matches, label: str) -> tuple[int, int, int]:
    tp = sum(predictions[i].class_name == label for i in matches)
    return (tp, sum(d.class_name == label for d in predictions) - tp,
            sum(d.class_name == label for d in truth) - tp)


def metrics(tp: int, fp: int, fn: int) -> tuple[float | None, float | None, float | None]:
    def ratio(n, d):
        return n / d if d else None
    return ratio(tp, tp + fp), ratio(tp, tp + fn), ratio(2 * tp, 2 * tp + fp + fn)

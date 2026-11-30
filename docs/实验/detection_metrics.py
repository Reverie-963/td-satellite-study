"""Single-class detection metrics for the course's 70° × 70° satellite scenes.

Truth rows are normalized (cx, cy, width, height), prediction rows prepend a
confidence score. Width and height refer to the original, untruncated boxes.
The label mapping covers 109°E … 179°E and 55°N … 15°S.
"""

from bisect import bisect_left
from itertools import groupby
from math import asin, ceil, cos, degrees, isfinite, radians, sin, sqrt

EARTH_RADIUS_KM = 6371.0
FPI_LEVELS = (0.25, 0.5, 1, 2, 4)
IOU_LEVELS = (0.2, 0.3, 0.4, 0.5)


def _box(row):
    x, y, w, h = map(float, row)
    if not all(map(isfinite, (x, y, w, h))) or w <= 0 or h <= 0:
        raise ValueError(f"Expected finite coordinates and positive box size: {row!r}")
    if not (0 <= x <= 1 and 0 <= y <= 1):
        raise ValueError(f"Box center lies outside the normalized scene: {row!r}")
    return x, y, w, h


def _angle(a, b):
    x, y = a[:2]
    u, v = b[:2]
    lat1, lat2 = radians(55 - 70 * y), radians(55 - 70 * v)
    h = sin((lat2 - lat1) / 2) ** 2
    h += cos(lat1) * cos(lat2) * sin(radians(70 * (u - x)) / 2) ** 2
    return degrees(2 * asin(sqrt(min(1.0, max(0.0, h)))))


def _iou(a, b):
    x, y, w, h = a
    u, v, s, t = b
    iw = max(0.0, min(x + w / 2, u + s / 2) - max(x - w / 2, u - s / 2))
    ih = max(0.0, min(y + h / 2, v + t / 2) - max(y - h / 2, v - t / 2))
    # At coincident edges floating-point subtraction can slightly exceed the area.
    overlap = min(iw * ih, w * h, s * t)
    return overlap / (w * h + s * t - overlap)


def _curve(ranked, level=None, *, matched=None, location_errors=None):
    """Independent greedy assignment at each criterion. Tied scores enter together."""
    if matched is None:
        matched = set()
    tp = fp = 0
    curve = [(None, 0, 0)]
    distances = []
    for score, group in groupby(ranked, key=lambda row: row[0]):
        for _, scene, angles, overlaps in group:
            candidates = angles if level is None else overlaps
            for quality, target in candidates:
                if (scene, target) in matched:
                    continue
                passes = quality < 3.0 if level is None else quality >= level
                if passes:
                    matched.add((scene, target))
                    tp += 1
                    if level is None:
                        distances.append(EARTH_RADIUS_KM * radians(quality))
                        if location_errors is not None:
                            location_errors[scene, target] = distances[-1]
                    break
                # Candidates are sorted from best to worst.
                fp += 1
                break
            else:
                fp += 1
        curve.append((score, tp, fp))
    return curve, distances


def _average_precision(curve, n_targets):
    if n_targets == 0:
        return None
    counts = [tp for _, tp, _ in curve]
    precision = [tp / (tp + fp) if tp + fp else 0.0 for _, tp, fp in curve]
    for i in range(len(precision) - 2, -1, -1):
        precision[i] = max(precision[i], precision[i + 1])
    precision.append(0.0)
    return sum(precision[bisect_left(counts, (r * n_targets + 99) // 100)]
               for r in range(101)) / 101


def _percentile(ordered, q):
    pos = (len(ordered) - 1) * q
    lower = int(pos)
    return ordered[lower] + (ordered[ceil(pos)] - ordered[lower]) * (pos - lower)


def _rank_candidates(scenes, predictions):
    unknown = predictions.keys() - scenes.keys()
    if unknown:
        raise ValueError(f"Predictions for unknown scenes: {sorted(unknown)[:3]}")

    ranked = []
    n_targets = 0
    for scene in sorted(scenes):
        truth = [_box(row) for row in scenes[scene]]
        n_targets += len(truth)
        for score, *coords in predictions.get(scene, ()):
            score = float(score)
            if not isfinite(score):
                raise ValueError("Candidate scores must be finite")
            box = _box(coords)
            angles = sorted((_angle(box, target), i) for i, target in enumerate(truth))
            overlaps = sorted(((_iou(box, target), i) for i, target in enumerate(truth)),
                              key=lambda item: (-item[0], item[1]))
            ranked.append((score, scene, angles, overlaps))
    ranked.sort(key=lambda row: -row[0])
    return ranked, n_targets


def matched_targets_at_threshold(truth, predictions, threshold, box_iou=0.5):
    """Return validation target identities using the same greedy matches as AP and FROC."""
    ranked, _ = _rank_candidates(truth, predictions)
    active = [row for row in ranked if row[0] >= threshold]
    centers, boxes = set(), set()
    _curve(active, matched=centers)
    _curve(active, level=box_iou, matched=boxes)
    return {"center": centers, "box": boxes}


def center_errors_at_threshold(truth, predictions, threshold):
    ranked, _ = _rank_candidates(truth, predictions)
    errors = {}
    if threshold is not None:
        _curve([row for row in ranked if row[0] >= threshold], location_errors=errors)
    return errors


def candidate_coverage(truth, predictions):
    """Count targets that ANY retained candidate covers, ignoring score and uniqueness.

    These independent per-target counts bound achievable one-to-one recall from above.
    They are for separating candidate generation from ranking, not for scoring a detector.
    """
    boxes = [_box(row) for row in truth]
    candidates = [_box(row[1:]) for row in predictions]
    return {
        "center_within_3deg": sum(any(_angle(box, c) < 3 for c in candidates)
                                 for box in boxes),
        "box_iou_at_least_0.5": sum(any(_iou(box, c) >= 0.5 for c in candidates)
                                    for box in boxes),
    }


def scene_score_counts(truth, predictions, iou=0.5):
    """Yield score, candidate count, center hits and box hits, grouped by score.

    Counts are increments for one scene. They can be added across independent
    copies of the scene without redoing one-to-one matching.
    """
    ranked, _ = _rank_candidates({0: truth}, {0: predictions})
    centers, _ = _curve(ranked)
    boxes, _ = _curve(ranked, iou)
    prev_count = prev_tp = prev_box_tp = 0
    for (score, tp, fp), (_, box_tp, _) in zip(centers[1:], boxes[1:]):
        yield score, tp + fp - prev_count, tp - prev_tp, box_tp - prev_box_tp
        prev_count, prev_tp, prev_box_tp = tp + fp, tp, box_tp


def evaluate_detections(scenes, predictions, *, max_fpi=1.0, score_threshold=None):
    """Return AP, FROC and a center-matched operating point using Python scalars.

    Missing prediction keys mean no candidates. Unknown keys are rejected so that a
    wrong validation subset cannot silently change the result. Scores sort descending;
    within a scene tied predictions keep their supplied order, tied truths keep theirs.
    AP uses 101 recall levels and whole score groups. FROC reports maximum attainable
    recall at or below each FP/image budget without interpolation.

    With no explicit score threshold, select maximum recall within the FP/image budget.
    If ties remain, pick the highest threshold. A null selected threshold denotes the
    reject-all rule (pass float('inf') to apply it on another set). A finite threshold
    includes equality. Undefined metrics, e.g. recall on background-only data, are null.
    """
    if not isfinite(max_fpi) or max_fpi < 0:
        raise ValueError("max_fpi must be finite and nonnegative")
    if score_threshold is not None:
        score_threshold = float(score_threshold)
        if not (isfinite(score_threshold) or score_threshold == float("inf")):
            raise ValueError("score_threshold must be finite or positive infinity")
    ranked, n_targets = _rank_candidates(scenes, predictions)
    centers, distances = _curve(ranked)
    n_scenes = len(scenes)
    froc = {}
    for budget in FPI_LEVELS:
        tp = max(tp for _, tp, fp in centers if fp <= budget * n_scenes)
        froc[str(budget)] = tp / n_targets if n_targets else None

    if score_threshold is None:
        point = max((row for row in centers if row[2] <= max_fpi * n_scenes),
                    key=lambda row: row[1])
        threshold, tp, fp = point
    else:
        threshold = score_threshold if isfinite(score_threshold) else None
        _, tp, fp = next(row for row in reversed(centers)
                         if row[0] is None or row[0] >= score_threshold)
    offsets = sorted(distances[:tp])
    return {
        "n_scenes": n_scenes, "n_targets": n_targets, "n_predictions": len(ranked),
        "center_ap_3deg": _average_precision(centers, n_targets),
        "center_froc": froc,
        "box_ap": {str(level): _average_precision(_curve(ranked, level)[0], n_targets)
                   for level in IOU_LEVELS},
        "operating_point": {
            "score_threshold": threshold, "tp": tp, "fp": fp, "fn": n_targets - tp,
            "recall": tp / n_targets if n_targets else None,
            "fpi": fp / n_scenes if n_scenes else None,
            "mean_km": sum(offsets) / tp if tp else None,
            "median_km": _percentile(offsets, 0.5) if tp else None,
            "p90_km": _percentile(offsets, 0.9) if tp else None,
        },
    }

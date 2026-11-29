"""Paired validation uncertainty for 3 vs 1 and 7 vs 1 IR frames.

Run with the local candidate JSON from temporal_structure_baseline.py.
The resampling unit is a storm or a connected set of co-occurring storms.
"""

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

from detection_metrics import candidate_coverage, scene_score_counts

MODELS = ("single_frame", "three_frames", "seven_frames")
METRICS = ("center_ap_3deg", "center_recall_at_1_fpi", "box_ap_0.5")


def storm_clusters(scenes):
    parent = {}

    def root(storm):
        parent.setdefault(storm, storm)
        while parent[storm] != storm:
            parent[storm] = parent[parent[storm]]
            storm = parent[storm]
        return storm

    scene_storms = {}
    for scene in scenes:
        storms = sorted(set(re.findall(r"NWP\d{4}(?=_|$)", scene)))
        if not storms:
            raise ValueError(f"Missing storm ID in scene {scene!r}")
        scene_storms[scene] = storms
        first = root(storms[0])
        for storm in storms[1:]:
            parent[root(storm)] = first
    groups = defaultdict(list)
    for scene, storms in scene_storms.items():
        groups[root(storms[0])].append(scene)
    return [groups[k] for k in sorted(groups)], len(parent)


def _cached_counts(truth, predictions, groups):
    unknown = predictions.keys() - truth.keys()
    if unknown:
        raise ValueError(f"Unknown prediction scenes: {sorted(unknown)[:3]}")
    records = []
    for cluster, scenes in enumerate(groups):
        for s in scenes:
            records.extend((cluster, score, n, tp, box_tp)
                           for score, n, tp, box_tp in scene_score_counts(
                               truth[s], predictions.get(s, [])))
    if not records:
        return np.empty((3, len(groups), 0), dtype=np.int32)
    scores = sorted({r[1] for r in records}, reverse=True)
    ranks = {score: i for i, score in enumerate(scores)}
    cache = np.zeros((3, len(groups), len(scores)), dtype=np.int32)
    for cluster, score, n, tp, box_tp in records:
        cache[:, cluster, ranks[score]] += (n, tp, box_tp)
    return cache


def _ap(hits, counts, targets):
    if targets == 0:
        return np.nan
    precision = np.divide(hits, counts, out=np.zeros_like(hits, dtype=float),
                          where=counts > 0)
    envelope = np.maximum.accumulate(precision[::-1])[::-1]
    required_hits = (np.arange(101) * targets + 99) // 100
    positions = np.searchsorted(hits, required_hits)
    return np.append(envelope, 0.0)[positions].mean()


def _rates(cache, multiplicity, scene_counts, target_counts):
    nscenes, targets = multiplicity @ scene_counts, multiplicity @ target_counts
    # Apply one set of cluster weights to all scores, then recover pooled curves.
    # Repeated clusters represent independent copies, with identical per-scene matches.
    cumulative = np.cumsum(np.einsum("c,mcs->ms", multiplicity, cache), axis=1)
    counts, hits, box_hits = np.pad(cumulative, ((0, 0), (1, 0)))
    recall = hits[counts - hits <= nscenes].max() / targets if targets else np.nan
    return np.array([_ap(hits, counts, targets), recall, _ap(box_hits, counts, targets)])


def compare(truth, predictions, *, resamples=2000, seed=20261129):
    groups, storm_count = storm_clusters(truth)
    if not groups or resamples < 1:
        raise ValueError("At least one scene and one resample are required")
    totals = np.array([sum(len(truth[s]) for s in g) for g in groups])
    sizes = np.array(list(map(len, groups)))
    caches = [_cached_counts(truth, predictions[m], groups) for m in MODELS]
    original = np.array([_rates(c, np.ones(len(groups), dtype=int), sizes, totals)
                         for c in caches])
    if not np.isfinite(original).all():
        raise ValueError("Original sample has no labeled targets")
    draws = np.random.default_rng(seed).multinomial(
        len(groups), np.full(len(groups), 1 / len(groups)), size=resamples)
    diffs = np.full((resamples, 2, len(METRICS)), np.nan)
    for i, weights in enumerate(draws):
        if weights @ totals:
            rates = np.array([_rates(c, weights, sizes, totals) for c in caches])
            diffs[i] = rates[1:] - rates[0]
    valid = diffs[np.isfinite(diffs[:, 0, 0])]
    if not len(valid):
        raise ValueError("No resample contains a labeled target")
    intervals = np.percentile(valid, [2.5, 97.5], axis=0)
    contrasts = {}
    for k, model in enumerate(MODELS[1:]):
        contrasts[f"{model}_minus_single_frame"] = {
            metric: {"delta": float(original[k + 1, j] - original[0, j]),
                     "ci95": intervals[:, k, j].tolist()}
            for j, metric in enumerate(METRICS)
        }
    coverage = {}
    for model, by_scene in predictions.items():
        counts = defaultdict(int)
        for scene, boxes in truth.items():
            for metric, count in candidate_coverage(boxes, by_scene.get(scene, [])).items():
                counts[metric] += count
        coverage[model] = dict(counts)
    return {"split": "val", "storms": storm_count, "clusters": len(groups),
            "scenes": int(sizes.sum()), "targets": int(totals.sum()),
            "seed": seed, "resamples": resamples, "valid_resamples": len(valid),
            "per_model_points": {m:dict(zip(METRICS, values.tolist()))
                                 for m, values in zip(MODELS, original)},
            "contrasts": contrasts, "candidate_coverage_counts": coverage}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidates", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--resamples", default=2000, type=int)
    parser.add_argument("--seed", default=20261129, type=int)
    args = parser.parse_args()
    data = json.loads(args.candidates.read_text())
    result = compare(data["truth"], data["predictions"],
                     resamples=args.resamples, seed=args.seed)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")

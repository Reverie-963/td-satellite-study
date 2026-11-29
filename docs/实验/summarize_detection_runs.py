"""Compare multiple full-scene detector runs on a shared validation set.

Pass --run NAME REPORT.json CANDIDATES.json once per model, reference first.
Candidate files use the sorted validation PNG order. Output contains aggregates.
"""
import argparse
import json
import math
from pathlib import Path
from zipfile import ZipFile

from detection_metrics import evaluate_detections, matched_targets_at_threshold
from multisource_baseline import paired_members
from paired_comparison import compare, indexed_validation


def confirm_score(reported, recomputed):
    if isinstance(reported, dict):
        if reported.keys() != recomputed.keys():
            raise ValueError("Inconsistent metric fields")
        for key in reported:
            confirm_score(reported[key], recomputed[key])
    elif reported is None or recomputed is None:
        if reported is not recomputed:
            raise ValueError("Inconsistent undefined metric")
    elif not math.isclose(reported, recomputed, abs_tol=1e-9, rel_tol=1e-10):
        raise ValueError(f"Candidate and report metrics differ: {reported} vs {recomputed}")


def validate_predictions(run, truth, predictions):
    if any(len(rows) > 12 for rows in predictions.values()):
        raise ValueError("The validation protocol permits at most 12 candidates per image")
    confirm_score(run["metrics"], evaluate_detections(truth, predictions))
    side = 5 / 70
    fixed = {scene: [(score, x, y, side, side) for score, x, y, _, _ in rows]
             for scene, rows in predictions.items()}
    confirm_score(run["fixed_box_metrics"], evaluate_detections(truth, fixed))


def subset_metrics(truth, predictions, scene_ids, threshold):
    subset = {s: truth[s] for s in sorted(scene_ids)}
    preds = {s: predictions[s] for s in subset}
    result = evaluate_detections(subset, preds, score_threshold=threshold)
    op = result["operating_point"]
    return {"scenes": result["n_scenes"], "targets": result["n_targets"],
            **{k: op[k] for k in ("tp", "fp", "fn", "recall", "fpi")}}


def summarize(archive_path, model_files, resamples=2000, seed=20261129):
    truth, preds = indexed_validation(archive_path, [(k, p) for k, _, p in model_files])
    with ZipFile(archive_path) as archive:
        paired = {Path(ir).stem for _, ir, _ in paired_members(archive.namelist(), "val")}
    if not paired.issubset(truth):
        raise ValueError("Paired microwave validation IDs do not match the IR set")
    subsets = {"single_target": [s for s in truth if len(truth[s]) == 1],
               "multiple_targets": [s for s in truth if len(truth[s]) > 1],
               "paired_microwave": paired, "unpaired_microwave": truth.keys() - paired}
    reports, stratified, overlaps = {}, {}, {}
    reference_hits = None
    num_targets = sum(map(len, truth.values()))
    protocol_fields = ("input_size", "epochs", "batch_size", "seed", "train_scenes",
                       "train_targets", "val_scenes", "val_targets")
    protocol = None
    for name, report_path, _ in model_files:
        run = json.loads(Path(report_path).read_text())
        settings = {k: run[k] for k in protocol_fields}
        if protocol is not None and settings != protocol:
            raise ValueError(f"Different validation protocol for {name}: {settings}")
        protocol = settings
        validate_predictions(run, truth, preds[name])
        reports[name] = run
        threshold = run["metrics"]["operating_point"]["score_threshold"]
        if threshold is None:
            threshold = math.inf
        stratified[name] = {k: subset_metrics(truth, preds[name], scenes, threshold)
                            for k, scenes in subsets.items()}
        hits = matched_targets_at_threshold(truth, preds[name], threshold)
        if len(hits["center"]) != run["metrics"]["operating_point"]["tp"]:
            raise ValueError(f"Inconsistent matched target identities for {name}")
        if reference_hits is None:
            reference_hits = hits
        else:
            overlaps[name] = {}
            for key, targets in hits.items():
                baseline = reference_hits[key]
                overlaps[name][key] = {"both": len(targets & baseline),
                                       "reference_only": len(baseline - targets),
                                       "comparator_only": len(targets - baseline),
                                       "neither": num_targets - len(targets | baseline)}
    paired_scores = compare(truth, preds, models=tuple(reports), resamples=resamples, seed=seed)
    return {"reference": next(iter(reports)), "protocol": protocol, "runs": reports,
            "paired_comparison": paired_scores, "strata_at_full_validation_threshold": stratified,
            "target_overlap_at_model_thresholds": overlaps}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--run", nargs=3, action="append", required=True,
                        metavar=("NAME", "REPORT", "CANDIDATES"))
    parser.add_argument("--resamples", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=20261129)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = summarize(args.archive, args.run, args.resamples, args.seed)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")

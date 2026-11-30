"""Compare native-resolution FCOS initializations on identical validation storms."""
import argparse
import json
from pathlib import Path

import numpy as np

from detection_metrics import center_errors_at_threshold, evaluate_detections, _angle
from paired_comparison import compare, indexed_validation, storm_clusters


def analyze(archive, runs):
    models = ("fcos", "fcos_transfer")
    files = [(m, runs/m/"best-center-predictions.json") for m in models]
    truth, predictions = indexed_validation(archive, files)
    comparison = compare(truth, predictions, models=models)
    errors = {}
    for model in models:
        scores = evaluate_detections(truth, predictions[model])
        done = json.loads((runs/model/"completed.json").read_bytes())
        if not np.isclose(scores["center_ap_3deg"],done["best"]["center"]):
            raise ValueError("Predictions differ from the completed center checkpoint")
        comparison["per_model_points"][model].update(scores["operating_point"])
        errors[model] = center_errors_at_threshold(truth, predictions[model], scores["operating_point"]["score_threshold"])
    scratch, transfer = (set(errors[m]) for m in models)
    common = sorted(scratch & transfer)
    comparison["overlap"] = dict(common=len(common),only_transfer=len(transfer-scratch),
                                 only_scratch=len(scratch-transfer),neither=comparison["targets"]-len(scratch|transfer))
    delta_by_scene = {}
    for s,k in common:
        delta_by_scene.setdefault(s,[]).append(errors["fcos_transfer"][s,k]-errors["fcos"][s,k])
    groups, _ = storm_clusters(truth)
    totals = np.array([sum(sum(delta_by_scene.get(s,[])) for s in g) for g in groups])
    counts = np.array([sum(len(delta_by_scene.get(s,[])) for s in g) for g in groups])
    samples = np.random.default_rng(20261129).multinomial(len(groups),np.full(len(groups),1/len(groups)),size=2000)
    den = samples @ counts
    valid = den>0
    comparison["common_center_error"] = {
        m:dict(mean=float(np.mean([errors[m][key] for key in common])),
               median=float(np.median([errors[m][key] for key in common])),
               p90=float(np.percentile([errors[m][key] for key in common],90))) for m in models}
    comparison["paired_mean_km_delta"] = dict(delta=float(totals.sum()/counts.sum()),
        ci95=np.percentile((samples[valid]@totals)/den[valid],[2.5,97.5]).tolist())
    missed = [(s,i) for s,rows in truth.items() for i in range(len(rows)) if (s,i) not in transfer]
    no_candidate = sum(not any(_angle(truth[s][i],p[1:])<3 for p in predictions["fcos_transfer"][s])
                       for s,i in missed)
    comparison["transfer_misses"] = dict(no_retained_candidate_within_3deg=no_candidate,
                                         nearby_candidate_but_unmatched_at_threshold=len(missed)-no_candidate)
    return comparison


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive",type=Path)
    p.add_argument("runs",type=Path)
    args = p.parse_args()
    print(json.dumps(analyze(args.archive,args.runs),indent=2,allow_nan=False))

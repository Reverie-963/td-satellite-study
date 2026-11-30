"""Conditional 24 h TD upgrade baselines using native IR and observed centers."""
import argparse
import io
import json
import math
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from detection_metrics import _angle, evaluate_detections
from three_device_results import fingerprint_and_truth
from paired_comparison import storm_clusters

# Fixed circular regions in the course longitude/latitude grid (degrees).
RADIUS = 3.
PAD = math.ceil(RADIUS * 640 / 70) + 1


def features(cube, x, y):
    cx, cy = 640*x - .5, 640*y - .5
    cols = np.arange(max(0, int(cx)-PAD), min(640, int(cx)+PAD+1))
    rows = np.arange(max(0, int(cy)-PAD), min(640, int(cy)+PAD+1))
    dx, dy = np.meshgrid((cols-cx)*70/640, (rows-cy)*70/640)
    r = np.hypot(dx, dy)
    a = cube[:, rows[0]:rows[-1]+1, cols[0]:cols[-1]+1]
    stats = []
    for mask in (r <= 1.5, (r > 1.5) & (r <= RADIUS)):
        v = a[:, mask]
        stats.extend([v.mean(1), v.std(1), np.quantile(v, .9, axis=1)])
    quadrants = [a[:, (r <= RADIUS) & (sx*dx >= 0) & (sy*dy >= 0)].mean(1)
                 for sx in (1,-1) for sy in (1,-1)
                 if np.any((r <= RADIUS) & (sx*dx >= 0) & (sy*dy >= 0))]
    stats.append(np.ptp(quadrants, axis=0))
    s = np.stack(stats, axis=1)
    # Archive order: T, T-1h, ..., T-6h. Same geographic window for all frames.
    return np.r_[s[0], s[0]-s[-1], s.mean(0), s.std(0)]


def match_centers(boxes, preds, threshold):
    matched = {}
    for score, x, y, w, h in sorted(preds, key=lambda row: -row[0]):
        if threshold is None or score < threshold:
            break
        candidates = [(_angle((x,y), b), k) for k,b in enumerate(boxes) if k not in matched]
        if candidates:
            distance, k = min(candidates)
            if distance < 3.:
                matched[k] = (x,y)
    return matched


def read_split(archive, split, preds=None, threshold=None):
    prefix = f"datasets/Multiple_frames_6h/{split}/images/"
    names = sorted(n for n in archive.namelist() if n.startswith(prefix) and n.endswith(".npy"))
    png_prefix = f"datasets/single_frame/ir/{split}/images/"
    png_stems = sorted(Path(n).stem for n in archive.namelist() if n.startswith(png_prefix) and n.endswith(".png"))
    if [Path(n).stem for n in names] != png_stems:
        raise ValueError("Sequence IDs differ from detector scene order")
    data, labels, detected, indices, keys = [], [], [], [], []
    for i,name in enumerate(names):
        stem = Path(name).stem
        label = f"datasets/Multiple_frames_6h/Multiple_frames_6h_two_class_labels/{split}/labels/TD_bbox/yolo/{stem}.txt"
        target_rows = [list(map(float,line.split())) for line in archive.read(label).decode().splitlines() if line.strip()]
        original = f"datasets/single_frame/ir/{split}/labels/TD_bbox/yolo/{stem}.txt"
        boxes = [list(map(float,line.split()[1:])) for line in archive.read(original).decode().splitlines() if line.strip()]
        # Align by center/box, not row order (multi-target scenes).
        classes = {tuple(row[1:]): int(row[0]) for row in target_rows}
        if len(classes) != len(boxes) or set(classes) != set(map(tuple,boxes)):
            raise ValueError(f"Unmatched target labels: {name}")
        centers = match_centers(boxes, preds[str(i)], threshold) if preds is not None else {}
        cube = np.load(io.BytesIO(archive.read(name)), allow_pickle=False)
        if cube.shape != (7,640,640) or cube.dtype != np.float32:
            raise ValueError(f"Unexpected IR sequence: {name}")
        for k,box in enumerate(boxes):
            if k in centers:
                detected.append(features(cube,*centers[k]))
                indices.append(len(data))
            data.append(features(cube,*box[:2]))
            labels.append(classes[tuple(box)])
            keys.append([stem, k])
    expected = {"train":(863,919,524),"val":(99,105,65)}[split]
    if (len(names),len(labels),sum(labels)) != expected:
        raise ValueError(f"Unexpected sample split: {split}")
    return np.asarray(data), np.asarray(labels), np.asarray(detected), np.array(indices,dtype=int), keys


def score(y,p):
    return dict(targets=len(y), positives=int(y.sum()), AP=float(average_precision_score(y,p)),
                Brier=float(brier_score_loss(y,p)))


def paired_brier(y, first, second, keys):
    # Resample whole co-occurring storm groups, preserving all targets per sampled group.
    by_scene = {}
    for i, (scene, _) in enumerate(keys):
        by_scene.setdefault(scene, []).append(i)
    clusters, storms = storm_clusters(by_scene)
    indices = [[i for scene in group for i in by_scene[scene]] for group in clusters]
    diff = (second-y)**2 - (first-y)**2
    sums = np.array([diff[idx].sum() for idx in indices])
    counts = np.array([len(idx) for idx in indices])
    draws = np.random.default_rng(20261129).integers(len(indices), size=(2000,len(indices)))
    interval = np.quantile(sums[draws].sum(1)/counts[draws].sum(1), [.025,.975])
    return dict(delta=float(diff.mean()), ci95=interval.tolist(), groups=len(clusters), storms=storms)


def run(args):
    _,truth = fingerprint_and_truth(args.archive)
    with ZipFile(args.detector) as b:
        done = json.loads(b.read("completed.json"))
        if done["protocol"]["model"] != "fcos_transfer":
            raise ValueError("Expected the verified FCOS transfer result")
        pred = json.loads(b.read("best-center-predictions.json"))
    op = evaluate_detections(truth,pred)["operating_point"]
    with ZipFile(args.archive) as z:
        tr,y,*_ = read_split(z,"train")
        val,v,auto,ids,keys = read_split(z,"val",pred,op["score_threshold"])
    if len(ids) != op["tp"]:
        raise ValueError("Detection matching differs from Task 1")
    results = {"train_targets":len(y), "train_positives":int(y.sum()),
               "constant":score(v,np.full(len(v),y.mean())), "matched":len(ids),
               "missed_upgrades":int(v.sum()-v[ids].sum())}
    details = dict(keys=keys, positive=v.tolist(), matched_indices=ids.tolist())
    for name,n in (("single",7),("history",28)):
        model = make_pipeline(StandardScaler(), LogisticRegression(C=1.,max_iter=2000))
        model.fit(tr[:,:n],y)
        probs = model.predict_proba(val[:,:n])[:,1]
        auto_probs = model.predict_proba(auto[:,:n])[:,1]
        results[name] = dict(known_center=score(v,probs), paired_known=score(v[ids],probs[ids]),
                             paired_detected=score(v[ids],auto_probs))
        details[name] = dict(known=probs.tolist(), detected=auto_probs.tolist(),
                             mean=model[0].mean_.tolist(), scale=model[0].scale_.tolist(),
                             coef=model[1].coef_[0].tolist(), intercept=float(model[1].intercept_[0]))
    current = np.asarray(details["single"]["known"])
    history = np.asarray(details["history"]["known"])
    results["history_minus_single_Brier"] = paired_brier(v,current,history,keys)
    results["detected_minus_known_history_Brier"] = paired_brier(
        v[ids],history[ids],np.asarray(details["history"]["detected"]),[keys[i] for i in ids])
    args.output.mkdir(parents=True,exist_ok=True)
    for name,obj in (("summary",results),("local_predictions_and_fit",details)):
        p=args.output/(name+".json")
        p.with_suffix(".tmp").write_text(json.dumps(obj,allow_nan=False,indent=2)+"\n",encoding="utf8")
        p.with_suffix(".tmp").replace(p)
    print(json.dumps(results,indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("archive","detector","output"):
        parser.add_argument("--"+key, type=Path, required=True)
    run(parser.parse_args())

"""Train matched single-frame and temporal detectors on the course IR archive.

Run: python temporal_structure_baseline.py /path/to/datasets.zip --output scores.json
The fixed 5-degree boxes are derived from the detected centers.
"""
import argparse
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image

from ir_baseline import peaks

GRID = 80
SCALE = 640 // GRID
BOX = 5.0 / 70.0
ANGLES = 2 * np.pi * np.arange(8) / 8
YY, XX = np.indices((GRID, GRID))
MODELS = ("single_frame", "three_frames", "seven_frames")


def load_truth(archive, split, stem):
    name = f"datasets/single_frame/ir/{split}/labels/TD_bbox/yolo/{stem}.txt"
    return [tuple(map(float, line.split()[1:])) for line in
            archive.read(name).decode().splitlines() if line.strip()]


def ring_summary(frame):
    """Brightness, azimuthal imbalance, and variation across eight directions."""
    padded = np.pad(frame, 8, mode="edge")
    features = [frame]
    for radius in (2, 4, 8):
        offsets = np.rint(radius * np.column_stack((np.sin(ANGLES), np.cos(ANGLES)))).astype(int)
        ring = np.stack([padded[8+y:8+y+GRID, 8+x:8+x+GRID] for y, x in offsets])
        mean = ring.mean(axis=0)
        cos_part = np.einsum("i,ijk->jk", np.cos(ANGLES).astype("f"), ring) / 8
        sin_part = np.einsum("i,ijk->jk", np.sin(ANGLES).astype("f"), ring) / 8
        features.extend([mean, frame - mean, np.hypot(cos_part, sin_part), ring.std(axis=0)])
    return np.stack(features, axis=-1)


def feature_sets(archive, name):
    # Archive order is T, T-1h, ..., T-6h. Preserve identical current data for all variants.
    cube = np.load(io.BytesIO(archive.read(name)), allow_pickle=False)
    if cube.shape != (7, 640, 640):
        raise ValueError(f"Unexpected sequence shape {cube.shape}")
    small = cube.reshape(7, GRID, SCALE, GRID, SCALE).mean(axis=(2, 4))
    rings = np.stack([ring_summary(frame) for frame in small])
    current = rings[0]
    # Track both local structure at T and changes at the same geographic point.
    selected = [1, 3, 5, 7, 9, 11]
    def temporal(n):
        history = rings[:n, :, :, :][..., selected]
        return np.concatenate([current, history[0] - history[-1],
                               history.mean(axis=0), history.std(axis=0)], axis=-1)
    return current, temporal(3), temporal(7)


def coordinates(box):
    return int(np.clip(box[1]*GRID, 0, GRID-1)), int(np.clip(box[0]*GRID, 0, GRID-1))


def training_rows(features, boxes, rng):
    """Equal contribution per target for centers, 96 sampled background cells per scene."""
    allowed = np.ones((GRID, GRID), dtype=bool)
    indices = []
    for box in boxes:
        y, x = coordinates(box)
        indices.append(y*GRID+x)
        allowed &= (XX-x)**2+(YY-y)**2 > 5**2
    negatives = rng.choice(np.flatnonzero(allowed), size=96, replace=False)
    rows = features.reshape(-1, features.shape[-1])
    return rows[indices], rows[negatives]


def fit_classifier(positive, background):
    pos, neg = np.concatenate(positive), np.concatenate(background)
    mean = (pos.mean(0) + neg.mean(0)) / 2
    scale = np.maximum(np.sqrt((pos.var(0) + neg.var(0)) / 2), 1e-5)
    pos, neg = (pos-mean)/scale, (neg-mean)/scale
    cov = (np.cov(pos, rowvar=False) + np.cov(neg, rowvar=False)) / 2
    weight = np.linalg.solve(cov + 0.2*np.eye(cov.shape[0]), pos.mean(0)-neg.mean(0))
    return mean, scale, weight


def decode(score_map):
    scores = score_map.copy()
    candidates = []
    for _ in range(12):
        y, x = np.unravel_index(scores.argmax(), scores.shape)
        candidates.append((float(scores[y, x]), (x+.5)/GRID, (y+.5)/GRID, BOX, BOX))
        scores[(XX-x)**2 + (YY-y)**2 <= 4**2] = -np.inf
    return candidates


def sequence_names(archive, split):
    prefix = f"datasets/Multiple_frames_6h/{split}/images/"
    return sorted(n for n in archive.namelist() if n.startswith(prefix) and n.endswith(".npy"))


def run(args):
    with ZipFile(args.archive) as archive:
        names = sequence_names(archive, "train")
        positives, negatives = [[] for _ in MODELS], [[] for _ in MODELS]
        # Separate, identically seeded RNGs ensure exactly the same samples for each variant.
        random = [np.random.default_rng(2026) for _ in MODELS]
        for i, name in enumerate(names):
            boxes = load_truth(archive, "train", Path(name).stem)
            for j, feats in enumerate(feature_sets(archive, name)):
                p, n = training_rows(feats, boxes, random[j])
                positives[j].append(p)
                negatives[j].append(n)
            if (i+1) % 200 == 0:
                print(f"Prepared {i+1}/{len(names)} training scenes", flush=True)
        classifiers = [fit_classifier(p, n) for p, n in zip(positives, negatives)]
        val = sequence_names(archive, "val")
        truth = {}
        preds = {m:{} for m in (*MODELS, "single_frame_DoG")}
        for name in val:
            stem = Path(name).stem
            truth[stem] = load_truth(archive, "val", stem)
            for tag, feats, (mean, scale, w) in zip(MODELS, feature_sets(archive, name), classifiers):
                score = np.einsum("ijk,k->ij", (feats-mean)/scale, w)
                preds[tag][stem] = decode(score)
            png = f"datasets/single_frame/ir/val/images/{stem}.png"
            with Image.open(io.BytesIO(archive.read(png))) as image:
                preds["single_frame_DoG"][stem] = [(*p, BOX, BOX) for p in peaks(image)]
        from detection_metrics import evaluate_detections
        out = {"train_scenes":len(names), "train_targets":sum(len(v) for v in positives[0]),
               "split":"val", "models":{k:evaluate_detections(truth,v) for k,v in preds.items()}}
        args.output.write_text(json.dumps(out, indent=2, allow_nan=False)+"\n")
        if args.candidates:
            args.candidates.write_text(json.dumps({"truth":truth, "predictions":preds}))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("archive", type=Path)
    ap.add_argument("--output", required=True, type=Path)
    ap.add_argument("--candidates", type=Path, help="Optional local file for paired diagnostics")
    run(ap.parse_args())

"""Paired, retrospective IR/ATMS full-scene centre and fixed-box detection.

python multisource_baseline.py /path/to/datasets.zip --output paired.json
Only train and validation members are opened. Requires NumPy and Pillow.
"""
import argparse
import io
import json
import re
from collections import defaultdict
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

import numpy as np
from PIL import Image

from detection_metrics import evaluate_detections

GRID = 80
CHANNELS = (2, 3, 4, 5, 6, 7, 16, 18)
RADII = (1, 3, 6)
BOX_SIDE = 5.0 / 70.0
FEATURE_SETS = {
    "ir": ("ir",),
    "mw": ("mw", "mask"),
    "ir_mw": ("ir", "mw", "mask"),
    "mask_only": ("mask",),
    "ir_mask": ("ir", "mask"),
}


def scene_time(path):
    times = set(re.findall(r"_(20\d{8})(?=_)", PurePosixPath(path).name))
    if len(times) != 1:
        raise ValueError(f"Expected a single UTC in {path}")
    return times.pop()


def paired_members(names, split):
    ir_prefix = f"datasets/single_frame/ir/{split}/images/"
    mw_prefix = f"datasets/single_frame/mw/{split}/images/"
    ir = {}
    mw = defaultdict(dict)
    for path in names:
        if not path.endswith(".png"):
            continue
        if path.startswith(ir_prefix):
            stamp = scene_time(path)
            if stamp in ir:
                raise ValueError(f"Repeated IR scene {stamp}")
            ir[stamp] = path
        elif path.startswith(mw_prefix):
            stamp = scene_time(path)
            channel = int(PurePosixPath(path).stem.rsplit("_", 1)[1])
            if channel in mw[stamp]:
                raise ValueError(f"Repeated MW scene/channel {stamp}/{channel}")
            mw[stamp][channel] = path
    for stamp, paths in sorted(mw.items()):
        if set(paths) != set(CHANNELS) or stamp not in ir:
            raise ValueError(f"Incomplete scene {stamp}")
        yield stamp, ir[stamp], paths


def read_boxes(archive, image_path):
    path = image_path.replace("/images/", "/labels/TD_bbox/yolo/")[:-4] + ".txt"
    rows = (line.split() for line in archive.read(path).decode().splitlines() if line.strip())
    return sorted(tuple(map(float, row[1:])) for row in rows)


def downsample(archive, member, mode):
    with Image.open(io.BytesIO(archive.read(member))) as image:
        if image.size != (640, 640):
            raise ValueError(f"Unexpected size {image.size} in {member}")
        if mode == "RGB" and image.mode != mode:
            raise ValueError(f"Unexpected microwave encoding in {member}")
        coarse = image.convert(mode).resize((GRID, GRID), Image.Resampling.NEAREST)
    return np.asarray(coarse, dtype=np.float32) / 255.0


def local_sum(fields, radius):
    # Clipped windows at map boundaries, computed for every output location.
    integral = np.pad(fields.astype(np.float64), ((1, 0), (1, 0), (0, 0)))
    integral = integral.cumsum(0).cumsum(1)
    axis = np.arange(GRID)
    lo = np.maximum(axis - radius, 0)
    hi = np.minimum(axis + radius + 1, GRID)
    return (integral[hi[:, None], hi] - integral[lo[:, None], hi]
            - integral[hi[:, None], lo] + integral[lo[:, None], lo])


def features(archive, ir_path, mw_paths):
    ir = downsample(archive, ir_path, "L")
    ir_fields = np.stack((ir, ir * ir), axis=-1)
    colors, masks = [], []
    for channel in CHANNELS:
        rgb = downsample(archive, mw_paths[channel], "RGB")
        # A proxy for likely rendered scan coverage, not an instrument quality flag.
        mask = np.any(rgb < 1, axis=-1, keepdims=True)
        colors.append(rgb * mask)
        masks.append(mask)
    colors = np.concatenate(colors, axis=-1)
    masks = np.concatenate(masks, axis=-1)
    coverage = masks.mean(axis=(0, 1))
    ir_stats, mw_stats, mask_stats = [], [], []
    for radius in RADII:
        n = local_sum(np.ones((GRID, GRID, 1)), radius)
        mean, second = (local_sum(ir_fields, radius) / n).transpose(2, 0, 1)
        ir_stats.extend([mean, np.sqrt(np.maximum(second - mean * mean, 0))])
        valid_n = local_sum(masks, radius)
        # Missing windows get a fixed neutral RGB value and an explicit coverage feature.
        denominator = np.repeat(valid_n, 3, axis=-1)
        means = np.full_like(denominator, 0.5)
        np.divide(local_sum(colors, radius), denominator, out=means, where=denominator > 0)
        mw_stats.append(means)
        mask_stats.append(valid_n / n)
    values = {
        "ir": np.stack(ir_stats, axis=-1).astype(np.float32),
        "mw": np.concatenate(mw_stats, axis=-1).astype(np.float32),
        "mask": np.concatenate(mask_stats, axis=-1).astype(np.float32),
    }
    return values, coverage


def sample_train(boxes, rng):
    yy, xx = np.mgrid[:GRID, :GRID] + 0.5
    distances = [np.hypot(xx - x * GRID, yy - y * GRID) for x, y, _, _ in boxes]
    nearest = np.min(distances, axis=0) if distances else np.full_like(xx, np.inf)
    positive = np.flatnonzero(nearest <= 1.6)
    negative = np.flatnonzero(nearest >= 5)
    selected = rng.choice(negative, min(128, len(negative)), replace=False)
    return (np.r_[positive, selected],
            np.r_[np.ones(len(positive), dtype=bool), np.zeros(len(selected), dtype=bool)])


def linear_discriminant(features_by_kind, target, kinds):
    """Equal-prior linear discriminant, standardized features and ridge covariance."""
    x = np.concatenate([features_by_kind[k] for k in kinds], axis=1).astype(np.float64)
    mean = x.mean(axis=0)
    scale = np.maximum(x.std(axis=0), 0.001)
    z = (x - mean) / scale
    means = [z[target == label].mean(axis=0) for label in (False, True)]
    centred = z - np.where(target[:, None], means[1], means[0])
    cov = centred.T @ centred / (len(target) - 2)
    weight = np.linalg.solve(cov + 0.2 * np.eye(cov.shape[0]), means[1] - means[0])
    intercept = -0.5 * (means[0] + means[1]) @ weight - mean @ (weight / scale)
    return weight / scale, intercept


def candidates(score):
    score = score.copy()
    yy, xx = np.ogrid[:GRID, :GRID]
    result = []
    for _ in range(12):
        y, x = np.unravel_index(np.argmax(score), score.shape)
        result.append((float(score[y, x]), (x + 0.5) / GRID, (y + 0.5) / GRID,
                       BOX_SIDE, BOX_SIDE))
        score[(yy - y) ** 2 + (xx - x) ** 2 <= 3.5 ** 2] = -np.inf
    return result


def run(archive_path):
    rng = np.random.default_rng(20261129)
    rows = defaultdict(list)
    labels = []
    scenes = {}
    predictions = {k: {} for k in FEATURE_SETS}
    report = {"grid": GRID, "mw_channels": list(CHANNELS), "partitions": {}}
    with ZipFile(archive_path) as archive:
        for split in ("train", "val"):
            paired = list(paired_members(archive.namelist(), split))
            coverage = []
            n_targets = 0
            for stamp, ir, mw in paired:
                boxes = read_boxes(archive, ir)
                mw_boxes = read_boxes(archive, mw[CHANNELS[0]])
                if np.shape(boxes) != np.shape(mw_boxes) or not np.allclose(boxes, mw_boxes, atol=0.00001):
                    raise ValueError(f"IR/MW target grid mismatch {stamp}")
                values, valid_fraction = features(archive, ir, mw)
                n_targets += len(boxes)
                coverage.append(valid_fraction)
                if split == "train":
                    index, y = sample_train(boxes, rng)
                    labels.append(y)
                    for kind, grid in values.items():
                        rows[kind].append(grid.reshape(GRID * GRID, -1)[index])
                else:
                    scenes[stamp] = boxes
                    for model, kinds in FEATURE_SETS.items():
                        w, b = models[model]
                        # einsum avoids spawning threaded BLAS for small inference grids.
                        grid = np.concatenate([values[k] for k in kinds], axis=-1)
                        score = np.einsum("yxf,f->yx", grid, w) + b
                        predictions[model][stamp] = candidates(score)
            report["partitions"][split] = {
                "paired_scenes": len(paired), "targets": n_targets,
                "mean_nonwhite_fraction_by_channel": np.mean(coverage, axis=0).tolist(),
            }
            if split == "train":
                rows = {k: np.concatenate(xs) for k, xs in rows.items()}
                target = np.concatenate(labels)
                if not np.any(target) or np.all(target):
                    raise ValueError("Expected two training classes")
                report["sampled_training_cells"] = [int((~target).sum()), int(target.sum())]
                models = {k: linear_discriminant(rows, target, kinds)
                          for k, kinds in FEATURE_SETS.items()}
    report["validation"] = {k: evaluate_detections(scenes, preds)
                            for k, preds in predictions.items()}
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = json.dumps(run(args.archive), indent=2, ensure_ascii=False, allow_nan=False)
    if args.output:
        args.output.write_text(result + "\n", encoding="utf-8")
    else:
        print(result)

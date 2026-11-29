"""Location-only control. Predict the same training-density peaks on every scene."""
import argparse
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from detection_metrics import evaluate_detections
from temporal_structure_baseline import GRID, decode


def box_labels(archive, split):
    prefix = f"datasets/single_frame/ir/{split}/labels/TD_bbox/yolo/"
    return {
        Path(name).stem: [tuple(map(float, row.split()[1:]))
                          for row in archive.read(name).decode().splitlines() if row.strip()]
        for name in sorted(archive.namelist()) if name.startswith(prefix) and name.endswith(".txt")
    }


def evaluate(archive_path):
    with ZipFile(archive_path) as archive:
        train = box_labels(archive, "train")
        val = box_labels(archive, "val")
    yy, xx = np.indices((GRID, GRID))
    density = np.zeros_like(xx, dtype=float)
    # Width fixed a priori at the half-width of a course box (2.5 degrees).
    bandwidth = 2.5 / 70 * GRID
    for boxes in train.values():
        for x, y, _, _ in boxes:
            distance2 = (xx + .5 - x*GRID)**2 + (yy + .5 - y*GRID)**2
            density += np.exp(-distance2 / (2*bandwidth**2))
    centers = decode(density)
    return evaluate_detections(val, dict.fromkeys(val, centers))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(json.dumps(evaluate(args.archive), indent=2)+"\n")

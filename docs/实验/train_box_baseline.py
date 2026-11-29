"""Train a small, single-frame IR box detector on the course train split; score val.

Requires Python 3.9+, torch, numpy, Pillow and the adjacent detection_metrics.py.
Example: python train_box_baseline.py /path/to/datasets.zip --output validation.json
"""
import argparse
import json
import math
import time
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F

SIZE = 160
GRID = SIZE // 8
TOP_K = 12


def load_split(archive, split):
    if split not in {"train", "val"}:
        raise ValueError("this baseline supports the course train and val splits")
    prefix = f"datasets/single_frame/ir/{split}/"
    images, truths = [], {}
    with ZipFile(archive) as z:
        paths = sorted(p for p in z.namelist() if p.startswith(prefix + "images/") and p.endswith(".png"))
        for index, path in enumerate(paths):
            with Image.open(BytesIO(z.read(path))) as image:
                resized = image.convert("L").resize((SIZE, SIZE), Image.Resampling.BOX)
                images.append(np.asarray(resized))
            label = path.replace("/images/", "/labels/TD_bbox/yolo/")[:-4] + ".txt"
            rows = [line.split() for line in z.read(label).decode().splitlines() if line.strip()]
            truths[str(index)] = [tuple(float(value) for value in row[1:5]) for row in rows]
    return torch.from_numpy(np.stack(images))[:, None], truths


def make_targets(truths, grid=GRID):
    occupied = torch.zeros(len(truths), grid, grid, dtype=torch.bool)
    target = torch.zeros(len(truths), 4, grid, grid)
    for frame_id, boxes in truths.items():
        i = int(frame_id)
        for x, y, w, h in boxes:
            gx, gy = min(int(x * grid), grid - 1), min(int(y * grid), grid - 1)
            if occupied[i, gy, gx]:
                raise ValueError("two centers share a cell; increase the grid resolution")
            occupied[i, gy, gx] = True
            target[i, :, gy, gx] = torch.tensor([
                x * grid - gx - .5, y * grid - gy - .5,
                math.log(w * grid), math.log(h * grid),
            ])
    return occupied, target


def block(inputs, outputs, kernel=3, stride=1, dilation=1):
    return nn.Sequential(
        nn.Conv2d(inputs, outputs, kernel, stride=stride, padding=dilation * (kernel // 2),
                  dilation=dilation, bias=False),
        nn.BatchNorm2d(outputs), nn.ReLU(inplace=True),
    )


class BoxNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            block(1, 12, kernel=5, stride=2), block(12, 20, stride=2),
            block(20, 32, stride=2), block(32, 32, dilation=2),
            block(32, 32, dilation=3), block(32, 24),
        )
        self.head = nn.Conv2d(24, 5, 1)
        with torch.no_grad():
            self.head.bias[0] = -3.5

    def forward(self, images):
        return self.head(self.features(images.float().div(255.)))


def training_loss(output, occupied, target):
    logits = output[:, 0]
    labels = occupied.float()
    ce = F.binary_cross_entropy_with_logits(logits, labels, reduction="none")
    prob = logits.sigmoid()
    prob_error = torch.where(occupied, 1 - prob, prob)
    focal = (ce * prob_error.square()).sum() / occupied.sum().clamp_min(1)
    mask = occupied.unsqueeze(1).expand_as(target)
    offsets = F.smooth_l1_loss(output[:, 1:].masked_select(mask), target.masked_select(mask))
    return focal + offsets


def fit(images, truths, epochs, batch, seed, device):
    occupied, target = make_targets(truths)
    model = BoxNet().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.001)
    order = torch.Generator().manual_seed(seed)
    losses = []
    for epoch in range(epochs):
        model.train()
        total_loss = 0.
        for idx in torch.randperm(len(images), generator=order).split(batch):
            optimizer.zero_grad(set_to_none=True)
            output = model(images[idx].to(device))
            loss = training_loss(output, occupied[idx].to(device), target[idx].to(device))
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(idx)
        losses.append(total_loss / len(images))
        print(f"epoch {epoch + 1}/{epochs}  loss {losses[-1]:.5f}", flush=True)
    return model, losses


def predict(model, images, batch, device):
    predictions = {}
    model.eval()
    with torch.inference_mode():
        for start in range(0, len(images), batch):
            output = model(images[start:start + batch].to(device)).cpu()
            grid = output.shape[-1]
            scores = output[:, 0:1].sigmoid()
            peaks = scores.eq(F.max_pool2d(scores, 3, stride=1, padding=1))
            for i in range(len(output)):
                cells = peaks[i, 0].nonzero().tolist()
                cells.sort(key=lambda p: -float(scores[i, 0, p[0], p[1]]))
                detections = []
                for gy, gx in cells[:TOP_K]:
                    dx, dy, lw, lh = output[i, 1:, gy, gx].tolist()
                    x = min(1., max(0., (gx + .5 + dx) / grid))
                    y = min(1., max(0., (gy + .5 + dy) / grid))
                    w = min(1., math.exp(min(4., lw)) / grid)
                    h = min(1., math.exp(min(4., lh)) / grid)
                    detections.append((float(scores[i, 0, gy, gx]), x, y, w, h))
                predictions[str(start + i)] = detections
    return predictions


def fixed_box_control(truths, predictions):
    """Re-score the same centers and confidences with the course-defined 5° boxes."""
    from detection_metrics import evaluate_detections
    side = 5. / 70.
    fixed = {scene: [(score, x, y, side, side) for score, x, y, _, _ in rows]
             for scene, rows in predictions.items()}
    sizes_deg = [(70 * w, 70 * h) for rows in predictions.values() for _, _, _, w, h in rows]
    return {
        "fixed_box_metrics": evaluate_detections(truths, fixed),
        "native_size_median_degrees_all_candidates": np.median(sizes_deg, axis=0).tolist(),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--batch-size", type=int, default=24)
    p.add_argument("--seed", type=int, default=20261129)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--device", default="cpu", choices=["cpu", "mps", "cuda"])
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--weights", type=Path, help="local checkpoint; never commit to repository")
    p.add_argument("--predictions", type=Path, help="optional local candidates; indices refer to sorted IR validation paths")
    args = p.parse_args()
    if min(args.epochs, args.threads, args.batch_size) <= 0:
        p.error("epochs, batch size and threads must be positive")
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    train, labels = load_split(args.archive, "train")
    started = time.monotonic()
    model, losses = fit(train, labels, args.epochs, args.batch_size, args.seed, args.device)
    seconds = time.monotonic() - started
    if args.weights:
        torch.save(model.state_dict(), args.weights)
    val, truths = load_split(args.archive, "val")
    preds = predict(model, val, args.batch_size, args.device)
    if args.predictions:
        args.predictions.write_text(json.dumps(preds))
    from detection_metrics import evaluate_detections
    report = {
        "model": "single-frame IR fully convolutional anchor-free box detector",
        "source": "TD_bbox/yolo", "input_size": SIZE, "output_grid": GRID, "top_k": TOP_K,
        "parameters": sum(p.numel() for p in model.parameters()), "seed": args.seed,
        "epochs": args.epochs, "batch_size": args.batch_size, "device": args.device,
        "threads": args.threads, "torch": str(torch.__version__), "train_seconds": round(seconds, 1),
        "train_scenes": len(train), "train_targets": sum(map(len, labels.values())),
        "train_loss_by_epoch": losses, "val_scenes": len(val),
        "val_targets": sum(map(len, truths.values())), "metrics": evaluate_detections(truths, preds),
        **fixed_box_control(truths, preds),
    }
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    print(args.output, flush=True)


if __name__ == "__main__":
    main()

"""Compact U-Net center heatmaps and CornerNet-style paired-corner detection.

Read single-frame IR train/val only, using the same image loader as BoxNet.
U-Net: https://arxiv.org/abs/1505.04597 . CornerNet: https://arxiv.org/abs/1808.01244 .
"""
import argparse
import json
import time
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from detection_metrics import evaluate_detections
from train_box_baseline import SIZE, TOP_K, block, fixed_box_control, load_split

GRID = SIZE // 4
SIDE = 5 / 70
CORNER_PEAKS = 32


class CenterUNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.entry = nn.Sequential(block(1, 12, 5, 2), block(12, 16, 3, 2))
        self.down1 = nn.Sequential(nn.MaxPool2d(2), block(16, 24), block(24, 24))
        self.down2 = nn.Sequential(nn.MaxPool2d(2), block(24, 40), block(40, 40))
        self.up1 = nn.Sequential(block(64, 24), block(24, 24))
        self.up2 = nn.Sequential(block(40, 16), block(16, 16))
        self.head = nn.Conv2d(16, 3, 1)
        nn.init.constant_(self.head.bias.data[:1], -3.)

    def forward(self, images):
        fine = self.entry(images.float() / 255)
        mid = self.down1(fine)
        deep = self.down2(mid)
        up = F.interpolate(deep, size=mid.shape[-2:], mode="nearest")
        mid = self.up1(torch.cat((mid, up), dim=1))
        up = F.interpolate(mid, size=fine.shape[-2:], mode="nearest")
        return self.head(self.up2(torch.cat((fine, up), dim=1))).unsqueeze(1)


class CornerHead(nn.Module):
    """A top-left corner looks to the right and down, a bottom-right to the left and up."""
    def __init__(self, top_left):
        super().__init__()
        self.top_left = top_left
        self.horizontal = block(32, 12)
        self.vertical = block(32, 12)
        self.skip = block(32, 12, 1)
        self.output = nn.Sequential(block(12, 12), nn.Conv2d(12, 4, 1))
        nn.init.constant_(self.output[-1].bias.data[:1], -3.)

    def directional_max(self, features, axis):
        if self.top_left:
            return features.flip([axis]).cummax(axis).values.flip([axis])
        return features.cummax(axis).values

    def forward(self, features):
        horizontal = self.directional_max(self.horizontal(features), -1)
        vertical = self.directional_max(self.vertical(features), -2)
        return self.output(horizontal + vertical + self.skip(features))


class PairedCorners(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = nn.Sequential(block(1, 12, 5, 2), block(12, 24, 3, 2),
                                      block(24, 32), block(32, 32, dilation=2),
                                      block(32, 32, dilation=3))
        self.top_left = CornerHead(True)
        self.bottom_right = CornerHead(False)

    def forward(self, images):
        features = self.backbone(images.float() / 255)
        return torch.stack((self.top_left(features), self.bottom_right(features)), dim=1)


def targets(truths, corners, grid=GRID):
    n = len(truths)
    k = 2 if corners else 1
    max_objects = max(1, max(map(len, truths.values())))
    heat = torch.zeros(n, k, grid, grid)
    offsets = torch.zeros(n, k, 2, grid, grid)
    ids = torch.zeros(n, k, max_objects, dtype=torch.long)
    mask = torch.zeros(n, max_objects, dtype=torch.bool)
    axis = torch.arange(-2, 3).float()
    gaussian = (-(axis[:, None].square() + axis.square()) / 2).exp()
    for name, boxes in truths.items():
        index = int(name)
        for obj, (x, y, w, h) in enumerate(boxes):
            points = [(x - w / 2, y - h / 2), (x + w / 2, y + h / 2)] if corners else [(x, y)]
            mask[index, obj] = True
            for j, (px, py) in enumerate(points):
                gx = min(grid - 1, max(0, int(px * grid)))
                gy = min(grid - 1, max(0, int(py * grid)))
                field = heat[index, j]
                if field[gy, gx] == 1:
                    raise ValueError("Two targets share the same keypoint bin")
                y0, y1 = max(0, gy-2), min(grid, gy+3)
                x0, x1 = max(0, gx-2), min(grid, gx+3)
                patch = gaussian[y0-gy+2:y1-gy+2, x0-gx+2:x1-gx+2]
                field[y0:y1, x0:x1] = torch.maximum(field[y0:y1, x0:x1], patch)
                offsets[index, j, :, gy, gx] = torch.tensor([px * grid - gx, py * grid - gy])
                ids[index, j, obj] = gy * grid + gx
    return heat, offsets, ids, mask


def loss_fn(pred, heat, offsets, ids, valid):
    logits = pred[:, :, 0]
    pos = heat.eq(1)
    p = logits.sigmoid()
    heat_loss = (F.softplus(-logits) * (1-p).square() * pos
                 + F.softplus(logits) * p.square() * (1-heat).pow(4)).sum() / pos.sum().clamp_min(1)
    select = pos[:, :, None].expand_as(offsets)
    delta_loss = F.smooth_l1_loss(pred[:, :, 1:3][select], offsets[select], reduction="sum")
    combined = heat_loss + delta_loss / pos.sum().clamp_min(1)
    if pred.shape[1] == 1:
        return combined
    # Matched corners from the same instance pull together. Different instances push apart.
    tags = pred[:, :, 3].flatten(-2).gather(2, ids)
    means = tags.mean(1)
    pull = ((tags - means[:, None]).square() * valid[:, None]).sum() / (2 * valid.sum()).clamp_min(1)
    pairs = torch.triu(valid[:, :, None] & valid[:, None], diagonal=1)
    distance = (means[:, :, None] - means[:, None]).abs()
    push = (F.relu(1-distance) * pairs).sum() / pairs.sum().clamp_min(1)
    return combined + 0.1 * (pull + push)


def peaks(head, limit):
    grid = head.shape[-1]
    scores = head[0].sigmoid()
    keep = scores.eq(F.max_pool2d(scores[None, None], 3, stride=1, padding=1)[0, 0])
    flat = keep.flatten().nonzero().flatten()
    selected = flat[torch.argsort(scores.flatten()[flat], descending=True, stable=True)[:limit]]
    y, x = selected // grid, selected % grid
    px = (x + head[1, y, x]) / grid
    py = (y + head[2, y, x]) / grid
    tag = head[3, y, x] if len(head) == 4 else torch.zeros_like(px)
    return torch.stack((scores[y, x], px, py, tag), dim=-1)


def corner_boxes(tl, br):
    # Match geometry and learned embeddings, then apply IoU suppression on decoded boxes.
    low, high = tl[:, None, 1:3], br[None, :, 1:3]
    size = high - low
    center = (low + high) / 2
    distance = (tl[:, None, 3] - br[None, :, 3]).abs()
    valid = (size > 0).all(-1) & (center >= 0).all(-1) & (center <= 1).all(-1) & (distance <= 1)
    coords = valid.nonzero()
    if not len(coords):
        return []
    i, j = coords.unbind(-1)
    scores = (tl[i, 0] + br[j, 0]) / 2
    xy = torch.cat((tl[i, 1:3], br[j, 1:3]), dim=-1)
    areas = size[i, j].prod(-1)
    order = torch.argsort(scores, descending=True, stable=True)
    boxes = []
    while len(order) and len(boxes) < TOP_K:
        first = order[0]
        a, b = i[first], j[first]
        boxes.append([float(scores[first]), *center[a,b].tolist(), *size[a,b].tolist()])
        rest = order[1:]
        overlap = (torch.minimum(xy[first, 2:], xy[rest, 2:]) -
                   torch.maximum(xy[first, :2], xy[rest, :2])).clamp_min(0).prod(-1)
        iou = overlap / (areas[first] + areas[rest] - overlap).clamp_min(1e-12)
        order = rest[iou <= .45]
    return boxes


@torch.inference_mode()
def predict(model, images, batch):
    model.eval()
    predictions = {}
    for start in range(0, len(images), batch):
        device = next(model.parameters()).device
        for i, heads in enumerate(model(images[start:start+batch].to(device)).cpu()):
            if len(heads) == 2:
                rows = corner_boxes(peaks(heads[0], CORNER_PEAKS), peaks(heads[1], CORNER_PEAKS))
            else:
                rows = [[score, min(1., max(0., x)), min(1., max(0., y)), SIDE, SIDE]
                        for score, x, y, _ in peaks(heads[0], TOP_K).tolist()]
            predictions[str(start + i)] = rows
    return predictions


def run(args):
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    images, labels = load_split(args.archive, 'train')
    corners = args.model == 'corner'
    train_targets = targets(labels, corners)
    model = PairedCorners() if corners else CenterUNet()
    opt = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.001)
    order = torch.Generator().manual_seed(args.seed)
    losses = []
    started = time.monotonic()
    for epoch in range(args.epochs):
        model.train()
        total = 0.
        for ids in torch.randperm(len(images), generator=order).split(args.batch_size):
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(model(images[ids]), *(v[ids] for v in train_targets))
            loss.backward()
            opt.step()
            total += float(loss.detach()) * len(ids)
        losses.append(total / len(images))
        print(f"{args.model} epoch {epoch+1}/{args.epochs}: loss {losses[-1]:.5f}", flush=True)
    seconds = time.monotonic() - started
    if args.weights:
        torch.save(model.state_dict(), args.weights)
    val, truth = load_split(args.archive, 'val')
    pred = predict(model, val, args.batch_size)
    if args.predictions:
        args.predictions.write_text(json.dumps(pred, allow_nan=False))
    metrics = evaluate_detections(truth, pred)
    if any(pred.values()):
        control = fixed_box_control(truth, pred)
    else:
        control = {"fixed_box_metrics": metrics, "native_size_median_degrees_all_candidates": [None, None]}
    config = {"model": "compact paired-corner detector" if corners else "compact center-heatmap U-Net",
              "box_mode": "learned paired corners" if corners else "course fixed 5 degrees",
              "heatmap_grid": GRID, "heatmap_gaussian_sigma_bins": 1.,
              "heatmap_gaussian_radius_bins": 2, "epochs": args.epochs, "batch_size": args.batch_size,
              "seed": args.seed, "input_size": SIZE, "top_k": TOP_K, "torch": str(torch.__version__),
              "optimizer": "AdamW lr=0.001 weight_decay=0.001", "device":"cpu", "threads":args.threads,
              "parameters":sum(p.numel() for p in model.parameters()), "train_seconds":round(seconds, 1),
              "train_loss_by_epoch":losses, "train_scenes":len(images),
              "train_targets":sum(map(len, labels.values())), "val_scenes":len(val),
              "val_targets":sum(map(len, truth.values())), "metrics":metrics, **control}
    if corners:
        config.update(corner_peaks_per_type=CORNER_PEAKS, tag_threshold=1., nms_iou=.45,
                      pull_weight=.1, push_weight=.1)
    args.output.write_text(json.dumps(config, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--model", choices=["unet","corner"], required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--predictions", type=Path)
    parser.add_argument("--seed", type=int, default=20261129)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size",type=int, default=24)
    parser.add_argument("--threads",type=int, default=2)
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.threads) < 1:
        parser.error("epochs, batch size and threads must be positive")
    run(args)

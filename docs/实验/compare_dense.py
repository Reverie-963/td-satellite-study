"""Compact FCOS and RetinaNet with a shared grayscale FPN on course IR.

Both consume 160-pixel full scenes. FCOS regresses distances at interior points.
RetinaNet assigns reference boxes by IoU and learns box offsets. Coordinates for
assignment and decoding are measured in resized-image pixels.
"""
import argparse
import json
import math
import time
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from detection_metrics import evaluate_detections
from train_box_baseline import SIZE, TOP_K, block, fixed_box_control, load_split
from train_yolo_baseline import iou

STRIDES = (4, 8, 16)
RATIOS = (.67, 1., 1.5)
SCALES = (1., 2. ** .5)
FCOS_RANGES = ((0., 16.), (16., 40.), (40., float("inf")))
NMS = .45


def layout(retina):
    sites, strides, levels, anchors = [], [], [], []
    for level, stride in enumerate(STRIDES):
        n = SIZE // stride
        ys, xs = torch.meshgrid(torch.arange(n), torch.arange(n), indexing="ij")
        xy = (torch.stack([xs, ys], -1).reshape(-1, 2).float() + .5) * stride
        if retina:
            wh = torch.tensor([(2 * stride * s * math.sqrt(r), 2 * stride * s / math.sqrt(r))
                               for s in SCALES for r in RATIOS])
            centers = xy.repeat_interleave(len(wh), dim=0)
            anchors.append(torch.cat([centers, wh.repeat(len(xy), 1)], dim=-1))
            xy = centers
        sites.append(xy)
        strides.append(torch.full((len(xy),), stride))
        levels.append(torch.full((len(xy),), level))
    return torch.cat(sites), torch.cat(strides), torch.cat(levels), torch.cat(anchors) if retina else None


class DensePyramid(nn.Module):
    def __init__(self, retina):
        super().__init__()
        self.retina = retina
        channels = 16
        self.stage4 = nn.Sequential(block(1, 8, kernel=5, stride=2), block(8, 16, stride=2))
        self.stage8 = nn.Sequential(block(16, 24, stride=2), block(24, 24))
        self.stage16 = nn.Sequential(block(24, 32, stride=2), block(32, 32))
        self.lateral = nn.ModuleList([nn.Conv2d(c, channels, 1) for c in (16, 24, 32)])
        self.head_cls = block(channels, channels)
        self.head_box = block(channels, channels)
        self.nanchors = len(RATIOS) * len(SCALES) if retina else 1
        self.logits = nn.Conv2d(channels, self.nanchors, 3, padding=1)
        self.offsets = nn.Conv2d(channels, self.nanchors * 4, 3, padding=1)
        self.centerness = None if retina else nn.Conv2d(channels, 1, 3, padding=1)
        nn.init.constant_(self.logits.bias, math.log(.01 / .99))
        nn.init.normal_(self.offsets.weight, std=.01)
        nn.init.zeros_(self.offsets.bias)

    def forward(self, images):
        base = self.stage4(images.float() / 255.)
        mid = self.stage8(base)
        top = self.lateral[2](self.stage16(mid))
        mid = self.lateral[1](mid) + F.interpolate(top, scale_factor=2, mode="nearest")
        base = self.lateral[0](base) + F.interpolate(mid, scale_factor=2, mode="nearest")
        cls_out, box_out, quality = [], [], []
        for feature in (base, mid, top):
            box_feature = self.head_box(feature)
            scores = self.logits(self.head_cls(feature))
            cls_out.append(scores.permute(0, 2, 3, 1).reshape(len(feature), -1))
            xywh = self.offsets(box_feature).permute(0, 2, 3, 1)
            box_out.append(xywh.reshape(len(feature), -1, 4))
            if self.centerness is not None:
                quality.append(self.centerness(box_feature).flatten(1))
        return torch.cat(cls_out, 1), torch.cat(box_out, 1), torch.cat(quality, 1) if quality else None


def assign_fcos(sites, strides, levels, truth):
    xy, wh = truth[:, :2], truth[:, 2:]
    lo, hi = xy - wh / 2., xy + wh / 2.
    distances = torch.cat([sites[:, None] - lo, hi - sites[:, None]], dim=-1)
    limit = torch.tensor(FCOS_RANGES)[levels]
    largest = distances.amax(-1)
    inside = (distances.amin(-1) > 0) & (largest >= limit[:, :1]) & (largest < limit[:, 1:])
    inside &= (sites[:, None] - xy).abs().amax(-1) <= 1.5 * strides[:, None]
    areas = wh.prod(-1).expand(len(sites), -1).masked_fill(~inside, float('inf'))
    best_area, chosen = areas.min(-1)
    positives = best_area.isfinite()
    ltrb = distances[torch.arange(len(sites)), chosen] / strides[:, None]
    extent = ltrb[positives]
    ratio = torch.minimum(extent[:, :2], extent[:, 2:]) / torch.maximum(extent[:, :2], extent[:, 2:])
    center = torch.zeros(len(sites))
    center[positives] = ratio.prod(-1).sqrt()
    return positives.to(torch.int8), ltrb, center


def assign_retina(anchors, truth):
    quality = iou(anchors[:, None], truth[None])
    best, chosen = quality.max(-1)
    labels = torch.full((len(anchors),), -1, dtype=torch.int8)
    labels[best < .4] = 0
    labels[best >= .5] = 1
    # Guarantee a positive even for subpixel offsets with no anchor over 0.5 IoU.
    closest = quality.argmax(0)
    if closest.unique().numel() != len(truth):
        raise ValueError("Two targets compete for the same low-quality anchor")
    chosen[closest] = torch.arange(len(truth))
    labels[closest] = 1
    target = truth[chosen]
    delta = torch.cat([(target[:, :2] - anchors[:, :2]) / anchors[:, 2:],
                       (target[:, 2:] / anchors[:, 2:]).log()], -1)
    return labels, delta, None


def focal(logits, labels):
    positive = labels == 1
    ce = F.binary_cross_entropy_with_logits(logits, positive.float(), reduction='none')
    pt = torch.exp(-ce)
    alpha = torch.where(positive, .25, .75)
    return ((1 - pt).square() * alpha * ce * (labels >= 0)).sum() / positive.sum().clamp_min(1)


def batch_loss(outputs, labels, target, center, retina):
    logits, offsets, quality = outputs
    pos = labels == 1
    cls_loss = focal(logits, labels)
    if not pos.any():
        return cls_loss
    if retina:
        reg = F.smooth_l1_loss(offsets[pos], target[pos], beta=1/9., reduction="sum")
        return cls_loss + reg / pos.sum()
    pred = offsets[pos].clamp(-6, 6).exp()
    gt = target[pos]
    inter = (torch.minimum(pred[:, :2], gt[:, :2]) + torch.minimum(pred[:, 2:], gt[:, 2:])).prod(-1)
    area_pred = (pred[:, :2] + pred[:, 2:]).prod(-1)
    area_gt = (gt[:, :2] + gt[:, 2:]).prod(-1)
    ratio = inter / (area_pred + area_gt - inter).clamp_min(1e-7)
    weights = center[pos]
    reg = (-ratio.clamp_min(1e-7).log() * weights).sum() / weights.sum().clamp_min(1e-7)
    return cls_loss + reg + F.binary_cross_entropy_with_logits(quality[pos], weights)


def decode(retina, outputs, geometry):
    sites, strides, _, anchors = geometry
    logits, offsets, quality = outputs
    if retina:
        centers = anchors[:, :2] + offsets[..., :2] * anchors[:, 2:]
        size = anchors[:, 2:] * offsets[..., 2:].clamp(-6, 6).exp()
        scores = logits.sigmoid()
    else:
        box = offsets.clamp(-6, 6).exp() * strides[:, None]
        centers = sites + (box[..., 2:] - box[..., :2]) / 2.
        size = box[..., 2:] + box[..., :2]
        scores = (logits.sigmoid() * quality.sigmoid()).sqrt()
    boxes = torch.cat([centers.clamp(0, SIZE), size], -1) / SIZE
    return scores, boxes


@torch.inference_mode()
def predictions(model, val, geometry, batch_size):
    model.eval()
    result = {}
    for start in range(0, len(val), batch_size):
        scores, boxes = decode(model.retina, model(val[start:start + batch_size]), geometry)
        for j, (values, candidates) in enumerate(zip(scores, boxes)):
            order = torch.argsort(values, descending=True, stable=True)
            kept = []
            while len(order) and len(kept) < TOP_K:
                first = order[0]
                kept.append([float(values[first]), *candidates[first].tolist()])
                rest = order[1:]
                order = rest[iou(candidates[first], candidates[rest]) <= NMS]
            result[str(start + j)] = kept
    return result


def run(args):
    retina = args.model == 'retina'
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    train, truth = load_split(args.archive, 'train')
    model = DensePyramid(retina)
    geometry = layout(retina)
    sites, strides, levels, anchors = geometry
    target_rows = []
    for index in range(len(train)):
        boxes = torch.tensor(truth[str(index)], dtype=torch.float32).reshape(-1, 4) * SIZE
        if not len(boxes):
            rows = (torch.zeros(len(sites), dtype=torch.int8), torch.zeros(len(sites), 4), torch.zeros(len(sites)))
        else:
            rows = assign_retina(anchors, boxes) if retina else assign_fcos(sites, strides, levels, boxes)
        target_rows.append(rows)
    labels = torch.stack([r[0] for r in target_rows])
    target = torch.stack([r[1] for r in target_rows])
    center = None if retina else torch.stack([r[2] for r in target_rows])
    del target_rows
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.001)
    order = torch.Generator().manual_seed(args.seed)
    loss_values = []
    level_counts = [int((labels[:, levels == k] == 1).sum()) for k in range(len(STRIDES))]
    if not (labels == 1).any(1).all():
        if any(len(truth[str(i)]) and not (labels[i] == 1).any() for i in range(len(train))):
            raise ValueError("Missing positive assignments on a labeled training scene")
    print(args.model, 'positive sites/anchors by level', level_counts, flush=True)
    t0 = time.monotonic()
    for epoch in range(args.epochs):
        model.train()
        epoch_loss = 0.
        for idx in torch.randperm(len(train), generator=order).split(args.batch_size):
            optimizer.zero_grad(set_to_none=True)
            loss = batch_loss(model(train[idx]), labels[idx], target[idx], None if retina else center[idx], retina)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item() * len(idx)
        loss_values.append(epoch_loss / len(train))
        print(f"{args.model} epoch {epoch+1}/{args.epochs} loss {loss_values[-1]:.4f}", flush=True)
    seconds = time.monotonic() - t0
    if args.weights:
        torch.save(model.state_dict(), args.weights)
    val, truths = load_split(args.archive, 'val')
    candidates = predictions(model, val, geometry, args.batch_size)
    if args.predictions:
        args.predictions.write_text(json.dumps(candidates, allow_nan=False))
    report = {
        'model': 'Compact RetinaNet' if retina else 'Compact FCOS',
        'input_size': SIZE, 'pyramid_strides': STRIDES, 'fpn_channels': 16,
        'parameters': sum(p.numel() for p in model.parameters()), 'pretraining': False,
        'seed': args.seed, 'epochs': args.epochs, 'batch_size': args.batch_size,
        'device': 'cpu', 'threads': args.threads, 'torch': str(torch.__version__),
        'optimizer': 'AdamW lr=0.001 wd=0.001', 'classification': 'focal alpha=0.25 gamma=2',
        'top_k': TOP_K, 'nms_iou': NMS, 'positive_assignments_per_level': level_counts,
        'regression': ('anchor deltas, smooth L1; positive IoU >=0.5, negative IoU <0.4, force best anchor'
                       if retina else 'ltrb log IoU with centerness weighting, BCE centerness'),
        'train_loss_by_epoch': loss_values, 'train_seconds': round(seconds, 1),
        'train_scenes': len(train), 'train_targets': sum(map(len, truth.values())),
        'val_scenes': len(val), 'val_targets': sum(map(len, truths.values())),
        'metrics': evaluate_detections(truths, candidates), **fixed_box_control(truths, candidates),
    }
    if retina:
        report.update(anchor_ratios=RATIOS, anchor_scales=SCALES, anchor_base_in_strides=2)
    else:
        report.update(max_distance_level_boundaries_px=[16, 40], center_sampling_radii_in_strides=1.5)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path)
    parser.add_argument('--model', choices=['fcos', 'retina'], required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--weights', type=Path)
    parser.add_argument('--predictions', type=Path)
    parser.add_argument('--batch-size', type=int, default=24)
    parser.add_argument('--epochs', type=int, default=12)
    parser.add_argument('--seed', type=int, default=20261129)
    parser.add_argument('--threads', type=int, default=2)
    args = parser.parse_args()
    if min(args.batch_size, args.epochs, args.threads) < 1:
        parser.error('epochs, batch size and threads must be positive')
    run(args)

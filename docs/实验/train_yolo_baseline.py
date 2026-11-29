"""Single-class, half-width YOLOv3-tiny for course IR, trained from scratch.

Architecture adapted from https://github.com/pjreddie/darknet/blob/master/cfg/yolov3-tiny.cfg
The two original anchor masks and relative dimensions are retained. The first conv
uses one grayscale channel. Our balanced BCE and AdamW training recipe is specified
below. No Ultralytics/Darknet software or external weights are required.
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
from train_box_baseline import SIZE, TOP_K, fixed_box_control, load_split

# Canonical Darknet 416px anchor pairs, scaled with the image as in multi-scale YOLO.
ANCHORS = ((10, 14), (23, 27), (37, 58), (81, 82), (135, 169), (344, 319))
GRIDS = (SIZE // 16, SIZE // 32)
NMS_IOU = 0.45
IGNORE_IOU = 0.5


def conv(cin, cout, k=3):
    return nn.Sequential(nn.Conv2d(cin, cout, k, padding=k // 2, bias=False),
                         nn.BatchNorm2d(cout), nn.LeakyReLU(.1, inplace=True))


class TinyYOLO(nn.Module):
    def __init__(self, width_factor=1):
        super().__init__()
        pool = nn.MaxPool2d(2, 2)
        def scaled(i, o, k=3):
            return conv(i * width_factor if i > 1 else i, o * width_factor, k)
        self.stem = nn.Sequential(scaled(1, 8), pool, scaled(8, 16), pool,
                                  scaled(16, 32), pool, scaled(32, 64), pool, scaled(64, 128))
        self.deep = nn.Sequential(pool, scaled(128, 256),
                                  nn.ZeroPad2d((0, 1, 0, 1)), nn.MaxPool2d(2, 1),
                                  scaled(256, 512), scaled(512, 128, 1))
        self.coarse = nn.Sequential(scaled(128, 256), nn.Conv2d(256 * width_factor, 18, 1))
        self.lateral = scaled(128, 64, 1)
        self.fine = nn.Sequential(scaled(128 + 64, 128), nn.Conv2d(128 * width_factor, 18, 1))
        for head in (self.coarse, self.fine):
            with torch.no_grad():
                head[-1].bias.reshape(3, 6)[:, 4].fill_(-4.)

    def forward(self, images):
        fine = self.stem(images.float() / 255.)
        deep = self.deep(fine)
        fused = torch.cat([F.interpolate(self.lateral(deep), scale_factor=2, mode="nearest"), fine], dim=1)
        outputs = (self.fine(fused), self.coarse(deep))
        return tuple(o.reshape(len(o), 3, 6, *o.shape[-2:]).permute(0, 1, 3, 4, 2)
                     for o in outputs)


def anchor_sizes(head):
    return torch.tensor(ANCHORS[3 * head:3 * head + 3], dtype=torch.float32) / 416.


def make_targets(truths, grids=GRIDS):
    dense = [torch.zeros(len(truths), 3, grid, grid, 5) for grid in grids]
    padded = torch.zeros(len(truths), max(map(len, truths.values())), 4)
    all_sizes = torch.cat([anchor_sizes(0), anchor_sizes(1)])
    for frame, boxes in truths.items():
        for i, (x, y, w, h) in enumerate(boxes):
            padded[int(frame), i] = torch.tensor((x, y, w, h))
            wh = torch.tensor((w, h))
            overlap = torch.minimum(all_sizes, wh).prod(dim=-1)
            shape_iou = overlap / (w * h + all_sizes.prod(-1) - overlap)
            anchor = int(shape_iou.argmax())
            head, a = divmod(anchor, 3)
            grid = grids[head]
            gx, gy = min(int(x * grid), grid - 1), min(int(y * grid), grid - 1)
            target = dense[head][int(frame), a, gy, gx]
            if target[4].item():
                raise ValueError("Two targets share a responsible anchor and grid cell")
            aw, ah = all_sizes[anchor]
            target[:] = torch.tensor((x * grid - gx, y * grid - gy,
                                      math.log(w / aw), math.log(h / ah), 1.))
    return dense, padded


def decode_boxes(raw, head):
    grid = raw.shape[2]
    gy, gx = torch.meshgrid(torch.arange(grid, device=raw.device),
                            torch.arange(grid, device=raw.device), indexing="ij")
    centers = (raw[..., :2].sigmoid() + torch.stack([gx, gy], dim=-1)) / grid
    priors = anchor_sizes(head).to(raw.device).reshape(1, 3, 1, 1, 2)
    sizes = raw[..., 2:4].clamp(-8, 8).exp() * priors
    return torch.cat([centers, sizes], dim=-1)


def iou(a, b):
    half_a = a[..., 2:] / 2
    half_b = b[..., 2:] / 2
    low = torch.maximum(a[..., :2] - half_a, b[..., :2] - half_b)
    high = torch.minimum(a[..., :2] + half_a, b[..., :2] + half_b)
    inter = (high - low).clamp_min(0).prod(-1)
    return inter / (a[..., 2:].prod(-1) + b[..., 2:].prod(-1) - inter).clamp_min(1e-12)


def loss_fn(outputs, targets, truth):
    batch = len(truth)
    loss = outputs[0].new_zeros(())
    positives = sum(t[..., 4].sum() for t in targets).clamp_min(1)
    background = outputs[0].new_zeros(())
    background_n = outputs[0].new_zeros(())
    for head, (raw, target) in enumerate(zip(outputs, targets)):
        with torch.no_grad():
            boxes = decode_boxes(raw.detach(), head).reshape(batch, -1, 1, 4)
            overlaps = iou(boxes, truth[:, None, :, :]).amax(dim=-1).reshape(raw.shape[:-1])
        positive = target[..., 4].bool()
        negative = ~positive & (overlaps < IGNORE_IOU)
        pred_pos = raw[positive]
        tar_pos = target[positive]
        if pred_pos.size(0):
            # MPS loss kernels flatten their operands. Column slices have row strides of 5 or 6.
            offsets = F.binary_cross_entropy_with_logits(
                pred_pos[:, :2].contiguous(), tar_pos[:, :2].contiguous(), reduction="sum")
            log_sizes = F.smooth_l1_loss(
                pred_pos[:, 2:4].contiguous(), tar_pos[:, 2:4].contiguous(), reduction="sum")
            object_and_class = F.softplus(-pred_pos[:, 4:]).sum()
            loss = loss + (2 * (offsets + log_sizes) + object_and_class) / positives
        background = background + F.softplus(raw[..., 4][negative]).sum()
        background_n = background_n + negative.sum()
    return loss + 5 * background / background_n.clamp_min(1)


def predict(model, images, batch, device):
    model.eval()
    preds = {}
    with torch.inference_mode():
        for start in range(0, len(images), batch):
            outputs = model(images[start:start + batch].to(device))
            scores, boxes = [], []
            for head, raw in enumerate(outputs):
                boxes.append(decode_boxes(raw, head).reshape(len(raw), -1, 4))
                scores.append((raw[..., 4].sigmoid() * raw[..., 5].sigmoid()).reshape(len(raw), -1))
            all_boxes = torch.cat(boxes, dim=1).cpu()
            all_scores = torch.cat(scores, dim=1).cpu()
            for scene, (boxes_i, scores_i) in enumerate(zip(all_boxes, all_scores)):
                order = torch.argsort(scores_i, descending=True, stable=True)
                kept = []
                while len(order) and len(kept) < TOP_K:
                    best = int(order[0])
                    kept.append((float(scores_i[best]), *boxes_i[best].tolist()))
                    other = order[1:]
                    order = other[iou(boxes_i[best], boxes_i[other]) <= NMS_IOU]
                preds[str(start + scene)] = kept
    return preds


def run(args):
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    train, truths = load_split(args.archive, "train")
    targets, padded = make_targets(truths)
    positive_counts = [t[..., 4].sum((0, 2, 3)).int().tolist() for t in targets]
    print(f"Loaded {len(train)} train images; positives by head/anchor: {positive_counts}", flush=True)
    model = TinyYOLO().to(args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.001)
    order = torch.Generator().manual_seed(args.seed)
    losses = []
    start = time.monotonic()
    for epoch in range(args.epochs):
        model.train()
        epoch_loss = 0.
        for idx in torch.randperm(len(train), generator=order).split(args.batch_size):
            optimizer.zero_grad(set_to_none=True)
            outputs = model(train[idx].to(args.device))
            loss = loss_fn(outputs, [t[idx].to(args.device) for t in targets],
                           padded[idx].to(args.device))
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item() * len(idx)
        losses.append(epoch_loss / len(train))
        print(f"Epoch {epoch + 1}/{args.epochs}: loss {losses[-1]:.5f}", flush=True)
    train_seconds = time.monotonic() - start
    if args.weights:
        torch.save(model.state_dict(), args.weights)
    val, val_truths = load_split(args.archive, "val")
    preds = predict(model, val, args.batch_size, args.device)
    if args.predictions:
        args.predictions.write_text(json.dumps(preds))
    metrics = evaluate_detections(val_truths, preds)
    result = {"model": "YOLOv3-tiny (half-width, single-channel, independent PyTorch implementation)",
              "source": "single-frame IR TD_bbox/yolo", "backbone_width": 0.5, "input_size": SIZE,
              "grids": GRIDS, "anchor_wh_416px": ANCHORS, "training_positives_by_head_anchor": positive_counts,
              "anchor_assignment": "single global best width-height IoU",
              "ignore_iou": IGNORE_IOU, "nms_iou": NMS_IOU, "top_k": TOP_K,
              "parameters": sum(p.numel() for p in model.parameters()), "pretraining": False,
              "seed": args.seed, "epochs": args.epochs, "batch_size": args.batch_size,
              "device": args.device, "threads": args.threads, "torch": str(torch.__version__),
              "optimizer": "AdamW lr=0.001 wd=0.001", "train_seconds": round(train_seconds, 1),
              "train_scenes": len(train), "train_targets": sum(map(len, truths.values())),
              "train_loss_by_epoch": losses, "val_scenes": len(val),
              "val_targets": sum(map(len, val_truths.values())), "metrics": metrics,
              **fixed_box_control(val_truths, preds)}
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--epochs", default=12, type=int)
    parser.add_argument("--batch-size", default=24, type=int)
    parser.add_argument("--seed", default=20261129, type=int)
    parser.add_argument("--threads", default=3, type=int)
    parser.add_argument("--device", default="cpu", choices=("cpu", "mps", "cuda"))
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--predictions", type=Path, help="Local only; same scene numbering as train_box_baseline.py")
    args = parser.parse_args()
    if min(args.epochs, args.threads, args.batch_size) <= 0:
        parser.error("epochs, batch size and threads must be positive")
    run(args)

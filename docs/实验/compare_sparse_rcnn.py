"""Compact Sparse R-CNN-family detector for the single-frame course IR benchmark.

Reference: Sun et al., CVPR 2021, "Sparse R-CNN: End-to-End Object Detection
With Learnable Proposals". This small local implementation uses a single feature
level, 12 learned boxes and proposal vectors, and two dynamic ROI refinement heads.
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
from train_detr_baseline import set_loss


WIDTH = 32
BOTTLENECK = 8
BINS = 3


def pool_regions(feature_map, boxes, bin_offsets):
    """Aligned bilinear ROI pooling, one sample per bin, on normalized cxcywh boxes."""
    batch, count, _ = boxes.shape
    xy = boxes[:, :, None, None, :2] + bin_offsets * boxes[:, :, None, None, 2:]
    grid = (2 * xy - 1).reshape(batch, count * BINS, BINS, 2)
    sampled = F.grid_sample(feature_map, grid, mode="bilinear", padding_mode="zeros",
                            align_corners=False)
    return sampled.reshape(batch, WIDTH, count, BINS * BINS).permute(0, 2, 3, 1)


class RegionHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.attention = nn.MultiheadAttention(WIDTH, 4, batch_first=True)
        self.attention_norm = nn.LayerNorm(WIDTH)
        self.generate_weights = nn.Linear(WIDTH, 2 * WIDTH * BOTTLENECK)
        self.narrow_norm = nn.LayerNorm(BOTTLENECK)
        self.wide_norm = nn.LayerNorm(WIDTH)
        self.merge = nn.Linear(BINS * BINS * WIDTH, WIDTH)
        self.region_norm = nn.LayerNorm(WIDTH)
        self.feedforward = nn.Sequential(nn.Linear(WIDTH, 2 * WIDTH), nn.ReLU(),
                                         nn.Linear(2 * WIDTH, WIDTH))
        self.output_norm = nn.LayerNorm(WIDTH)
        self.classify = nn.Linear(WIDTH, 2)
        self.refine = nn.Linear(WIDTH, 4)
        nn.init.zeros_(self.refine.weight)
        nn.init.zeros_(self.refine.bias)

    def forward(self, pooled, proposal, boxes):
        contexts, _ = self.attention(proposal, proposal, proposal, need_weights=False)
        h = self.attention_norm(proposal + contexts)
        # Each proposal generates its own two pointwise channel-mixing matrices.
        first, second = self.generate_weights(h).chunk(2, dim=-1)
        first = first.reshape(*h.shape[:2], WIDTH, BOTTLENECK)
        second = second.reshape(*h.shape[:2], BOTTLENECK, WIDTH)
        roi = self.narrow_norm(pooled @ first).relu()
        roi = self.wide_norm(roi @ second).relu()
        h = self.region_norm(h + self.merge(roi.flatten(2)))
        h = self.output_norm(h + self.feedforward(h))
        delta = self.refine(h)
        center = (boxes[..., :2] + boxes[..., 2:] * delta[..., :2]).clamp(0, 1)
        size = (boxes[..., 2:] * delta[..., 2:].clamp(-3., 3.).exp()).clamp(1.e-4, 1.)
        return self.classify(h), torch.cat((center, size), dim=-1), h


class CompactSparseRCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = nn.Sequential(block(1, 12, kernel=5, stride=2),
                                      block(12, 20, stride=2), block(20, WIDTH, stride=2),
                                      block(WIDTH, WIDTH), block(WIDTH, WIDTH, dilation=2))
        self.proposals = nn.Embedding(TOP_K, WIDTH)
        # Deterministic equal-area seed centers, independent of course truth or basin.
        y, x = torch.meshgrid((torch.arange(3) + .5) / 3,
                              (torch.arange(4) + .5) / 4, indexing="ij")
        centers = torch.stack((x.flatten(), y.flatten()), dim=-1)
        seeds = torch.cat((centers, torch.full_like(centers, .32)), dim=1)
        self.box_logits = nn.Parameter(torch.logit(seeds))
        axes = (torch.arange(BINS) + .5) / BINS - .5
        oy, ox = torch.meshgrid(axes, axes, indexing="ij")
        self.register_buffer("bin_offsets", torch.stack((ox, oy), dim=-1))
        self.heads = nn.ModuleList([RegionHead(), RegionHead()])

    def forward(self, images):
        features = self.backbone(images.float() / 255.)
        boxes = self.box_logits.sigmoid().unsqueeze(0).expand(len(images), -1, -1)
        vectors = self.proposals.weight.unsqueeze(0).expand(len(images), -1, -1)
        outputs = []
        for head in self.heads:
            regions = pool_regions(features, boxes, self.bin_offsets)
            logits, new_boxes, vectors = head(regions, vectors, boxes)
            outputs.append((logits, new_boxes))
            boxes = new_boxes.detach()
        return outputs


def fit(images, truths, args):
    model = CompactSparseRCNN().to(args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0005, weight_decay=.0001)
    order = torch.Generator().manual_seed(args.seed)
    labels = [torch.tensor(truths[str(i)], dtype=torch.float32, device=args.device).reshape(-1, 4)
              for i in range(len(images))]
    losses = []
    for epoch in range(args.epochs):
        model.train()
        total = 0.
        for ids in torch.randperm(len(images), generator=order).split(args.batch_size):
            stages = model(images[ids].to(args.device))
            targets = [labels[i] for i in ids.tolist()]
            loss = sum(set_loss(logits, boxes, targets) for logits, boxes in stages) / len(stages)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.)
            optimizer.step()
            total += loss.item() * len(ids)
        losses.append(total / len(images))
        print(f"Epoch {epoch + 1}/{args.epochs}: {losses[-1]:.5f}", flush=True)
    return model, losses


@torch.inference_mode()
def predict(model, images, batch_size, device):
    predictions = {}
    model.eval()
    for start in range(0, len(images), batch_size):
        logits, boxes = model(images[start:start + batch_size].to(device))[-1]
        scores = logits.softmax(-1)[..., 1:2]
        rows = torch.cat((scores, boxes), dim=-1).cpu().tolist()
        for i, scene in enumerate(rows):
            predictions[str(start + i)] = sorted(scene, key=lambda r: -r[0])
    return predictions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--predictions", type=Path)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--seed", type=int, default=20261129)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    args = parser.parse_args()
    if min(args.epochs, args.threads, args.batch_size) < 1:
        parser.error("epochs, batch size and threads must be positive")
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    images, labels = load_split(args.archive, "train")
    start = time.monotonic()
    model, losses = fit(images, labels, args)
    seconds = time.monotonic() - start
    if args.weights:
        torch.save(model.state_dict(), args.weights)
    val, truths = load_split(args.archive, "val")
    predictions = predict(model, val, args.batch_size, args.device)
    if args.predictions:
        args.predictions.write_text(json.dumps(predictions, allow_nan=False))
    result = {
        "model": "Compact Sparse R-CNN-style detector, two dynamic ROI heads",
        "source": "single-frame grayscale IR, native TD_bbox/yolo", "input_size": SIZE,
        "refinement_heads": 2, "top_k": TOP_K, "width": WIDTH, "dynamic_bottleneck": BOTTLENECK,
        "roi_bins_per_axis": BINS, "roi_sampling_ratio": 1, "feature_stride": 8,
        "proposals": "learnable boxes seeded on a 3x4 grid (width=height=0.32) and learnable vectors",
        "loss": "Hungarian matching each head; class:L1:GIoU=1:5:2; average both heads",
        "optimizer": "AdamW lr=0.0005 wd=0.0001", "initialization": "scratch", "nms": False,
        "parameters": sum(p.numel() for p in model.parameters()), "seed": args.seed,
        "epochs": args.epochs, "batch_size": args.batch_size, "device": args.device,
        "threads": args.threads, "torch": str(torch.__version__), "train_seconds": round(seconds, 1),
        "train_scenes": len(images), "train_targets": sum(map(len, labels.values())),
        "train_loss_by_epoch": losses, "val_scenes": len(val), "val_targets": sum(map(len, truths.values())),
        "metrics": evaluate_detections(truths, predictions), **fixed_box_control(truths, predictions),
    }
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()

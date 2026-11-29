"""Course SSDLite comparison: torchvision SSD and SSDLiteHead with a small grayscale MobileNetV3."""
import argparse
import json
import time
from pathlib import Path

import torch
import torchvision
from torch import nn
from torchvision.models import mobilenet_v3_small
from torchvision.models.detection.anchor_utils import DefaultBoxGenerator
from torchvision.models.detection.ssd import SSD
from torchvision.models.detection.ssdlite import SSDLiteHead
from torchvision.ops import box_convert, box_iou

from detection_metrics import evaluate_detections
from train_box_baseline import SIZE, TOP_K, fixed_box_control, load_split


class MobileNetFeatures(nn.Module):
    """Emit stride 8, 16 and 32 outputs from the official MobileNetV3-Small backbone."""
    def __init__(self):
        super().__init__()
        self.features = mobilenet_v3_small(weights=None, width_mult=0.5).features
        stem = self.features[0][0]
        self.features[0][0] = nn.Conv2d(1, stem.out_channels, 3, stride=2, padding=1, bias=False)
        self.taps = (3, 8, 12)
        self.out_channels = [self.features[i].out_channels for i in self.taps]

    def forward(self, x):
        maps = {}
        for i, layer in enumerate(self.features):
            x = layer(x)
            if i in self.taps:
                maps[str(i)] = x
        return maps


def make_model():
    backbone = MobileNetFeatures()
    anchors = DefaultBoxGenerator([[2], [2], [2]], scales=[0.05, 0.12, 0.25, 0.50])
    head = SSDLiteHead(backbone.out_channels, anchors.num_anchors_per_location(), 2, nn.BatchNorm2d)
    return SSD(backbone, anchors, (SIZE, SIZE), 2, image_mean=[0.5], image_std=[0.5],
               head=head, score_thresh=0.0, nms_thresh=0.45, detections_per_img=TOP_K,
               iou_thresh=0.5, topk_candidates=400, positive_fraction=0.25)


def pixel_targets(labels):
    targets = []
    for i in range(len(labels)):
        boxes = torch.tensor(labels[str(i)], dtype=torch.float32).reshape(-1, 4)
        targets.append({"boxes": box_convert(boxes, "cxcywh", "xyxy") * SIZE,
                        "labels": torch.ones(len(boxes), dtype=torch.long)})
    return targets


@torch.inference_mode()
def anchor_diagnostics(model, labels):
    """Measure matches on training annotations with the model's actual preset boxes."""
    model.eval()
    frame, _ = model.transform([torch.zeros(1, SIZE, SIZE)])
    features = list(model.backbone(frame.tensors).values())
    defaults = model.anchor_generator(frame, features)[0]
    per_location = model.anchor_generator.num_anchors_per_location()
    counts = [x.shape[-1] * x.shape[-2] * a for x, a in zip(features, per_location)]
    by_level = [0] * len(counts)
    below = 0
    for target in pixel_targets(labels):
        if not len(target["boxes"]):
            continue
        overlaps = box_iou(target["boxes"], defaults)
        below += int((overlaps.amax(dim=1) < model.proposal_matcher.high_threshold).sum())
        selected = model.proposal_matcher(overlaps) >= 0
        for i, level in enumerate(selected.split(counts)):
            by_level[i] += int(level.sum())
    return {"matched_defaults_by_level": by_level, "targets_below_anchor_iou_threshold": below}


def train(model, images, labels, args):
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.001)
    order = torch.Generator().manual_seed(args.seed)
    targets = pixel_targets(labels)
    history = []
    model.train()
    for epoch in range(args.epochs):
        total = 0.0
        for indices in torch.randperm(len(images), generator=order).split(args.batch_size):
            batch = list(images[indices].float().div(255).unbind(0))
            components = model(batch, [targets[i] for i in indices.tolist()])
            loss = sum(components.values())
            if not torch.isfinite(loss):
                raise ValueError(f"Non-finite loss at epoch {epoch + 1}")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total += loss.item() * len(indices)
        history.append(total / len(images))
        print(f"SSDLite epoch {epoch + 1}/{args.epochs}: loss {history[-1]:.4f}", flush=True)
    return history


@torch.inference_mode()
def predict(model, images, batch_size):
    model.eval()
    result = {}
    for start in range(0, len(images), batch_size):
        batch = list(images[start:start + batch_size].float().div(255).unbind(0))
        for i, detection in enumerate(model(batch)):
            boxes = box_convert(detection["boxes"], "xyxy", "cxcywh") / SIZE
            valid = (boxes[:, 2:] > 0).all(dim=1)
            rows = torch.cat((detection["scores"][:, None], boxes), dim=1)
            result[str(start + i)] = rows[valid].tolist()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--predictions", type=Path)
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--seed", type=int, default=20261129)
    args = parser.parse_args()
    if min(args.threads, args.epochs, args.batch_size) < 1:
        parser.error("threads, epochs and batch size must be positive")
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    model = make_model()
    images, labels = load_split(args.archive, "train")
    started = time.monotonic()
    losses = train(model, images, labels, args)
    elapsed = time.monotonic() - started
    if args.weights:
        torch.save(model.state_dict(), args.weights)
    val, truths = load_split(args.archive, "val")
    predictions = predict(model, val, args.batch_size)
    if args.predictions:
        args.predictions.write_text(json.dumps(predictions, allow_nan=False))
    report = {
        "model": "SSDLite, torchvision SSDLiteHead + half-width MobileNetV3-Small",
        "source": "single-frame IR TD_bbox/yolo", "input_size": SIZE, "top_k": TOP_K,
        "feature_maps": [20, 10, 5], "backbone_width": 0.5, "initialization": "scratch",
        "box_head": "native learned", "anchor_scales": [0.05, 0.12, 0.25, 0.50],
        "anchor_aspect_ratios": [[2], [2], [2]], "hard_negative_ratio": 3,
        "anchor_match_iou": 0.5, "nms_iou": 0.45, "pre_nms_topk": 400,
        "optimizer": "AdamW, lr 0.001, weight decay 0.001", "device": "cpu",
        "train_scenes": len(images), "train_targets": sum(map(len, labels.values())),
        "val_scenes": len(val), "val_targets": sum(map(len, truths.values())),
        "parameters": sum(p.numel() for p in model.parameters()), "train_seconds": round(elapsed, 1),
        "seed": args.seed, "epochs": args.epochs, "batch_size": args.batch_size,
        "threads": args.threads, "torch": torch.__version__, "torchvision": torchvision.__version__,
        "train_loss_by_epoch": losses, "metrics": evaluate_detections(truths, predictions),
        "training_anchor_diagnostics": anchor_diagnostics(model, labels),
        **fixed_box_control(truths, predictions),
    }
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(args.output, flush=True)


if __name__ == "__main__":
    main()

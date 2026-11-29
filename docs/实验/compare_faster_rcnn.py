"""Compact Faster R-CNN on the course full-scene infrared train/validation split.

Uses torchvision's RPN, RoIAlign and two-stage detector with a small, randomly
initialized backbone. The input transform preserves the 160 px IR image scale.
"""
import argparse
import json
import time
from pathlib import Path

import torch
import torchvision
from torch import nn
from torchvision.models.detection import FasterRCNN
from torchvision.models.detection.anchor_utils import AnchorGenerator
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor, TwoMLPHead
from torchvision.ops import MultiScaleRoIAlign, box_convert

from detection_metrics import evaluate_detections
from train_box_baseline import SIZE, TOP_K, block, fixed_box_control, load_split

ANCHORS = (8, 12, 20)
RATIOS = (0.75, 1., 1.3333333333333333)
RPN_PRE, RPN_POST = 180, 48
ROI_SIZE, ROI_FEATURES = 3, 64


def detector():
    backbone = nn.Sequential(block(1, 12, kernel=5, stride=2),
                             block(12, 24, stride=2), block(24, 32, stride=2),
                             block(32, 32, dilation=2), block(32, 32, dilation=3))
    backbone.out_channels = 32
    head = TwoMLPHead(backbone.out_channels * ROI_SIZE ** 2, ROI_FEATURES)
    return FasterRCNN(
        backbone, min_size=SIZE, max_size=SIZE, image_mean=[0.], image_std=[1.],
        rpn_anchor_generator=AnchorGenerator((ANCHORS,), (RATIOS,)),
        rpn_pre_nms_top_n_train=RPN_PRE, rpn_pre_nms_top_n_test=RPN_PRE,
        rpn_post_nms_top_n_train=RPN_POST, rpn_post_nms_top_n_test=RPN_POST,
        rpn_batch_size_per_image=96, rpn_fg_iou_thresh=.5, rpn_bg_iou_thresh=.25,
        box_roi_pool=MultiScaleRoIAlign(["0"], ROI_SIZE, sampling_ratio=2),
        box_head=head, box_predictor=FastRCNNPredictor(ROI_FEATURES, 2),
        box_batch_size_per_image=32, box_detections_per_img=TOP_K,
        box_score_thresh=0., box_nms_thresh=.45,
    )


def training_targets(truths):
    targets = []
    for idx in range(len(truths)):
        xywh = torch.tensor(truths[str(idx)], dtype=torch.float32).reshape(-1, 4)
        boxes = box_convert(xywh, in_fmt="cxcywh", out_fmt="xyxy") * SIZE
        targets.append({"boxes": boxes, "labels": torch.ones(len(boxes), dtype=torch.int64)})
    return targets


def train(model, images, labels, args):
    targets = training_targets(labels)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.001)
    order = torch.Generator().manual_seed(args.seed)
    losses = []
    for epoch in range(args.epochs):
        model.train()
        sums = {}
        for ids in torch.randperm(len(images), generator=order).split(args.batch_size):
            batch = list(images[ids].float().div_(255.).unbind())
            details = model(batch, [targets[i] for i in ids.tolist()])
            loss = sum(details.values())
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite Faster R-CNN loss at epoch {epoch + 1}")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            for key, item in details.items():
                sums[key] = sums.get(key, 0.) + item.detach().item() * len(ids)
        losses.append({k: v / len(images) for k, v in sums.items()})
        print(f"Epoch {epoch + 1}/{args.epochs}, loss {sum(losses[-1].values()):.5f}", flush=True)
    return losses


@torch.inference_mode()
def predict(model, images, batch_size):
    model.eval()
    predictions = {}
    for start in range(0, len(images), batch_size):
        batch = list(images[start:start + batch_size].float().div_(255.).unbind())
        for i, result in enumerate(model(batch)):
            boxes = box_convert(result["boxes"] / SIZE, in_fmt="xyxy", out_fmt="cxcywh")
            rows = torch.cat([result["scores"][:, None], boxes], dim=1)
            predictions[str(start + i)] = rows.tolist()
    return predictions


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--weights", type=Path)
    p.add_argument("--predictions", type=Path)
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--batch-size", type=int, default=24)
    p.add_argument("--seed", type=int, default=20261129)
    p.add_argument("--threads", type=int, default=2)
    args = p.parse_args()
    if min(args.epochs, args.threads, args.batch_size) < 1:
        p.error("epochs, batch size and threads must be positive")
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    model = detector()
    train_images, labels = load_split(args.archive, "train")
    start = time.monotonic()
    losses = train(model, train_images, labels, args)
    seconds = time.monotonic() - start
    if args.weights:
        torch.save(model.state_dict(), args.weights)
    val, truths = load_split(args.archive, "val")
    predictions = predict(model, val, args.batch_size)
    if args.predictions:
        args.predictions.write_text(json.dumps(predictions, allow_nan=False))
    report = {
        "model": "Faster R-CNN (torchvision, compact backbone and RoI head)",
        "pretrained": False, "input_size": SIZE, "top_k": TOP_K, "native_boxes": True,
        "anchor_sizes_px": ANCHORS, "aspect_ratios": RATIOS, "backbone_stride": 8,
        "rpn_pre_nms_top_k": RPN_PRE, "rpn_post_nms_top_k": RPN_POST,
        "rpn_fg_iou": .5, "rpn_bg_iou": .25, "rpn_nms_iou": .7,
        "roi_pool_size": ROI_SIZE, "roi_head_features": ROI_FEATURES, "roi_nms_iou": .45,
        "optimizer": "AdamW", "lr": .001, "weight_decay": .001,
        "seed": args.seed, "epochs": args.epochs, "batch_size": args.batch_size,
        "device": "cpu", "threads": args.threads, "torch": str(torch.__version__),
        "torchvision": str(torchvision.__version__), "train_seconds": round(seconds, 1),
        "parameters": sum(p.numel() for p in model.parameters()),
        "train_scenes": len(train_images), "train_targets": sum(map(len, labels.values())),
        "train_loss_by_epoch": [sum(item.values()) for item in losses],
        "train_components_by_epoch": losses, "val_scenes": len(val),
        "val_targets": sum(map(len, truths.values())),
        "metrics": evaluate_detections(truths, predictions), **fixed_box_control(truths, predictions),
    }
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()

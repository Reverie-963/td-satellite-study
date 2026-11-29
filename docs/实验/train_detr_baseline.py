"""Train a compact DETR-family baseline from scratch on the course's single-frame IR.

This local configuration uses a small CNN, a position-aware Transformer, and
one-to-one bipartite set supervision. Requires torch, scipy, numpy and Pillow.
"""
import argparse
import json
import math
import time
from pathlib import Path

import scipy
from scipy.optimize import linear_sum_assignment
import torch
from torch import nn
from torch.nn import functional as F

from detection_metrics import evaluate_detections
from train_box_baseline import SIZE, TOP_K, block, fixed_box_control, load_split


def position_encoding(grid, width):
    """Sine and cosine position features for rows and columns of the CNN grid."""
    phase = (torch.arange(grid) + 0.5) * (2 * math.pi / grid)
    frequencies = 10000 ** (-torch.arange(width // 4) / (width // 4))
    angles = phase[:, None] * frequencies
    signals = torch.stack([angles.sin(), angles.cos()], dim=-1).flatten(1)
    rows = signals[:, None].expand(grid, grid, -1)
    cols = signals[None, :].expand(grid, grid, -1)
    return torch.cat([rows, cols], dim=-1).reshape(1, grid * grid, width)


class CompactDETR(nn.Module):
    """10 x 10 image tokens and 12 learned object queries; no NMS."""
    def __init__(self, image_size=SIZE):
        super().__init__()
        width = 48
        self.backbone = nn.Sequential(
            block(1, 12, kernel=5, stride=2), block(12, 20, stride=2),
            block(20, 32, stride=2), block(32, width, stride=2), block(width, width),
        )
        self.register_buffer("positions", position_encoding(image_size // 16, width))
        self.queries = nn.Embedding(TOP_K, width)
        self.encoder = nn.TransformerEncoderLayer(
            width, nhead=4, dim_feedforward=96, dropout=0.1, batch_first=True,
        )
        decoder_layer = nn.TransformerDecoderLayer(
            width, nhead=4, dim_feedforward=96, dropout=0.1, batch_first=True,
        )
        self.decoder = nn.TransformerDecoder(decoder_layer, num_layers=2)
        self.class_head = nn.Linear(width, 2)
        self.box_head = nn.Sequential(
            nn.Linear(width, width), nn.ReLU(), nn.Linear(width, width),
            nn.ReLU(), nn.Linear(width, 4),
        )
        # A generic 10%-of-frame starting size; sizes remain trainable for every query.
        with torch.no_grad():
            self.box_head[-1].bias[2:].fill_(math.log(.1 / .9))

    def forward(self, images):
        tokens = self.backbone(images.float() / 255.).flatten(2).transpose(1, 2)
        memory = self.encoder(tokens + self.positions)
        queries = self.queries.weight.unsqueeze(0).expand(len(images), -1, -1)
        outputs = self.decoder(queries, memory)
        return self.class_head(outputs), self.box_head(outputs).sigmoid()


def giou(boxes, targets):
    """Generalized IoU with broadcastable tensors in normalized cx, cy, w, h."""
    lower_a, upper_a = boxes[..., :2] - boxes[..., 2:] / 2, boxes[..., :2] + boxes[..., 2:] / 2
    lower_b = targets[..., :2] - targets[..., 2:] / 2
    upper_b = targets[..., :2] + targets[..., 2:] / 2
    intersection = (torch.minimum(upper_a, upper_b) - torch.maximum(lower_a, lower_b))
    overlap = intersection.clamp_min(0).prod(-1)
    union = (boxes[..., 2:].prod(-1) + targets[..., 2:].prod(-1) - overlap).clamp_min(1e-8)
    enclosing = (torch.maximum(upper_a, upper_b) - torch.minimum(lower_a, lower_b)).prod(-1)
    return overlap / union - (enclosing - union) / enclosing.clamp_min(1e-8)


def set_loss(logits, boxes, targets):
    """Assign each target one query independently per scene, then apply DETR losses."""
    counts = [len(t) for t in targets]
    if max(counts) > boxes.shape[1]:
        raise ValueError("An image has more targets than object queries")
    classes = torch.zeros(logits.shape[:2], device=logits.device, dtype=torch.long)
    if not any(counts):
        return F.cross_entropy(logits.transpose(1, 2), classes)

    padded = nn.utils.rnn.pad_sequence(targets, batch_first=True)
    with torch.no_grad():
        prob = logits.softmax(-1)[..., 1:2]
        l1 = (boxes[:, :, None] - padded[:, None]).abs().sum(-1)
        cost = -prob + 5 * l1 - 2 * giou(boxes[:, :, None], padded[:, None])
        costs = cost.cpu().numpy()

    matched_boxes, matched_targets = [], []
    for i, count in enumerate(counts):
        if count:
            queries, labels = linear_sum_assignment(costs[i, :, :count])
            classes[i, queries.tolist()] = 1
            matched_boxes.append(boxes[i, queries.tolist()])
            matched_targets.append(targets[i][labels.tolist()])

    foreground = torch.cat(matched_boxes)
    truth = torch.cat(matched_targets)
    class_loss = F.cross_entropy(logits.transpose(1, 2), classes,
                                 weight=logits.new_tensor([.1, 1.]))
    l1_loss = (foreground - truth).abs().sum(-1).mean()
    return class_loss + 5 * l1_loss + 2 * (1 - giou(foreground, truth)).mean()


def train(images, labels, args):
    device = torch.device(args.device)
    model = CompactDETR().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0005, weight_decay=0.0001)
    order = torch.Generator().manual_seed(args.seed)
    targets = [torch.tensor(labels[str(i)], dtype=torch.float32, device=device).reshape(-1, 4)
               for i in range(len(images))]
    train_losses = []
    for epoch in range(args.epochs):
        model.train()
        total = 0.
        for ids in torch.randperm(len(images), generator=order).split(args.batch_size):
            logits, boxes = model(images[ids].to(device))
            loss = set_loss(logits, boxes, [targets[i] for i in ids.tolist()])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.)
            optimizer.step()
            total += loss.item() * len(ids)
        train_losses.append(total / len(images))
        print(f"epoch {epoch + 1}/{args.epochs} loss {train_losses[-1]:.5f}", flush=True)
    return model, train_losses


@torch.inference_mode()
def predict(model, images, batch_size, device):
    model.eval()
    predictions = {}
    for start in range(0, len(images), batch_size):
        logits, boxes = model(images[start:start + batch_size].to(device))
        scores = logits.softmax(-1)[..., 1:2]
        rows = torch.cat([scores, boxes], dim=-1).cpu().tolist()
        for i, detections in enumerate(rows):
            predictions[str(start + i)] = sorted(detections, key=lambda d: -d[0])
    return predictions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--weights", type=Path, help="local checkpoint")
    parser.add_argument("--predictions", type=Path, help="local per-scene candidates")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--seed", type=int, default=20261129)
    parser.add_argument("--threads", type=int, default=3)
    parser.add_argument("--device", choices=["cpu", "mps", "cuda"], default="cpu")
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.threads) < 1:
        parser.error("epochs, batch size and threads must be positive")
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    images, labels = load_split(args.archive, "train")
    started = time.monotonic()
    model, losses = train(images, labels, args)
    seconds = time.monotonic() - started
    if args.weights:
        torch.save(model.state_dict(), args.weights)
    val, truths = load_split(args.archive, "val")
    detections = predict(model, val, args.batch_size, args.device)
    if args.predictions:
        args.predictions.write_text(json.dumps(detections, allow_nan=False))
    report = {
        "model": "Compact DETR (local CNN/Transformer, Hungarian set prediction)",
        "initialization": "scratch", "input_size": SIZE, "queries": TOP_K,
        "model_width": 48, "attention_heads": 4, "encoder_layers": 1, "decoder_layers": 2,
        "feature_grid": SIZE // 16, "top_k": TOP_K, "nms": False,
        "seed": args.seed, "epochs": args.epochs, "batch_size": args.batch_size,
        "device": args.device, "threads": args.threads, "torch": str(torch.__version__),
        "scipy": scipy.__version__, "optimizer": "AdamW", "lr": 0.0005,
        "weight_decay": 0.0001, "cost_weights_class_l1_giou": [1, 5, 2],
        "background_class_weight": 0.1, "gradient_clip_norm": 1.,
        "parameters": sum(p.numel() for p in model.parameters()), "train_seconds": round(seconds, 1),
        "train_scenes": len(images), "train_targets": sum(map(len, labels.values())),
        "train_loss_by_epoch": losses, "val_scenes": len(val),
        "val_targets": sum(map(len, truths.values())),
        "metrics": evaluate_detections(truths, detections),
        **fixed_box_control(truths, detections),
    }
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(args.output, flush=True)


if __name__ == "__main__":
    main()

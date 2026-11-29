"""Time full-resolution FCOS training steps for a local MPS or CUDA device."""
import argparse
import io
import json
import os
import time
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image
import torch
import torchvision
from torchvision.models.detection import fcos_resnet50_fpn


def samples(archive, split, count):
    prefix = f"datasets/single_frame/ir/{split}/images/"
    names = sorted(n for n in archive.namelist() if n.startswith(prefix) and n.endswith(".png"))
    if not 0 < count <= len(names):
        raise ValueError(f"Requested {count} scenes from split of size {len(names)}")
    images, targets = [], []
    for name in names[:count]:
        with Image.open(io.BytesIO(archive.read(name))) as image:
            if image.mode != "L" or image.size != (640, 640):
                raise ValueError("Expected original 640 x 640 grayscale course IR image")
            pixels = torch.from_numpy(np.array(image)).float().div_(255)
        images.append(pixels.expand(3, -1, -1).contiguous())
        label = name.replace("/images/", "/labels/TD_bbox/yolo/")[:-4] + ".txt"
        rows = [list(map(float, row.split()[1:5])) for row in
                archive.read(label).decode().splitlines() if row.strip()]
        boxes = torch.tensor(rows).reshape(-1, 4) * 640
        targets.append({"boxes": torchvision.ops.box_convert(boxes, "cxcywh", "xyxy"),
                        "labels": torch.ones(len(rows), dtype=torch.long)})
    return images, targets


def check(archive_path, device, batch_size, steps):
    if device == "mps" and os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") == "1":
        raise RuntimeError("Disable PYTORCH_ENABLE_MPS_FALLBACK to measure native execution.")
    backend = torch.backends.mps if device == "mps" else torch.cuda
    if not backend.is_available():
        raise RuntimeError(f"{device} unavailable to this process (torch {torch.__version__}).")
    synchronize = torch.mps.synchronize if device == "mps" else torch.cuda.synchronize
    torch.manual_seed(20261129)
    with ZipFile(archive_path) as archive:
        images, targets = samples(archive, "train", batch_size)
        validation, _ = samples(archive, "val", 1)
    images = [x.to(device) for x in images]
    targets = [{k: v.to(device) for k, v in row.items()} for row in targets]
    model = fcos_resnet50_fpn(weights=None, weights_backbone=None, num_classes=2,
                              min_size=640, max_size=640).to(device)
    transform_sizes = model.transform(images)[0].image_sizes
    if any(hw != (640, 640) for hw in transform_sizes):
        raise RuntimeError(f"Transformed dimensions changed: {transform_sizes}")
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0001)
    durations, losses = [], []
    for index in range(steps + 1):
        synchronize()
        start = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        values = model(images, targets)
        loss = sum(values.values())
        loss.backward()
        optimizer.step()
        synchronize()
        elapsed = time.perf_counter() - start
        value = loss.detach().item()
        if not np.isfinite(value):
            raise RuntimeError("Nonfinite training loss")
        if index:
            durations.append(elapsed)
            losses.append(value)
    model.eval()
    with torch.no_grad():
        pred = model([validation[0].to(device)])[0]
        synchronize()
    if not all(torch.isfinite(pred[k]).all().item() for k in ("scores", "boxes")):
        raise RuntimeError("Nonfinite validation predictions")
    return {"device": device, "torch": str(torch.__version__), "torchvision": str(torchvision.__version__),
            "model": "torchvision FCOS ResNet-50 FPN", "weights": "random for hardware probe",
            "input_hw": transform_sizes[0], "batch_size": batch_size, "steps_after_warmup": steps,
            "parameters": sum(p.numel() for p in model.parameters()), "step_seconds": durations,
            "images_per_second_on_repeated_batch": batch_size / float(np.median(durations)),
            "training_losses": losses, "validation_forward_completed": True}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--device", choices=["mps", "cuda"], required=True)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--steps", type=int, default=3)
    args = parser.parse_args()
    if min(args.batch_size, args.steps) < 1:
        parser.error("Batch size and timed steps must be positive")
    print(json.dumps(check(args.archive, args.device, args.batch_size, args.steps), indent=2))

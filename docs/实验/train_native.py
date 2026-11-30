"""Train one course detector with native 640px IR, checkpoint and validate each epoch."""
import argparse
import io
import json
import math
import os
import platform
import tempfile
import time
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image
import torch
import torchvision
from torchvision import models, ops

import compare_keypoints as keypoints
import compare_sparse_rcnn as sparse
import train_box_baseline as cnn
import train_detr_baseline as detr
import train_yolo_baseline as yolo
from detection_metrics import evaluate_detections

TV = {
    "fcos": models.detection.fcos_resnet50_fpn,
    "retina": models.detection.retinanet_resnet50_fpn_v2,
    "faster": models.detection.fasterrcnn_resnet50_fpn_v2,
    "ssd": models.detection.ssdlite320_mobilenet_v3_large,
}
MODELS = ("fcos", "yolo", "cnn", "retina", "unet", "corner", "faster", "ssd", "detr", "sparse")
VARIANTS = {"yolo_3ir": "yolo", "detr_r50_transfer": "hf_detr", "fcos_transfer": "fcos",
            "faster_transfer": "faster", "yolo11l_transfer": "yolo11l", "retina_transfer": "retina"}
TRANSFER = {
    "retina_transfer": (models.detection.RetinaNet_ResNet50_FPN_V2_Weights.COCO_V1,
                        ("head.classification_head.cls_logits",)),
    "fcos_transfer": (models.detection.FCOS_ResNet50_FPN_Weights.COCO_V1,
                      ("head.classification_head.cls_logits",)),
    "faster_transfer": (models.detection.FasterRCNN_ResNet50_FPN_V2_Weights.COCO_V1,
                        ("roi_heads.box_predictor.cls_score", "roi_heads.box_predictor.bbox_pred")),
}
SIZE = 640
SEED = 20261129


class TemporalIR:
    """Keep full-precision historical frames on disk and assemble individual batches."""
    def __init__(self, current, archive, names, directory):
        self.current = current
        with tempfile.TemporaryFile(dir=directory) as file:
            self.history = np.memmap(file, mode="w+", dtype=np.float32,
                                     shape=(len(names), 2, SIZE, SIZE))
        for i, name in enumerate(names):
            path = name.replace("/single_frame/ir/", "/Multiple_frames_6h/")[:-4] + ".npy"
            cube = np.load(io.BytesIO(archive.read(path)), allow_pickle=False)
            if cube.shape != (7, SIZE, SIZE) or cube.dtype != np.float32:
                raise ValueError(f"Unexpected sequence format for {path}")
            past = cube[1:3]
            if not np.isfinite(past).all():
                raise ValueError(f"Missing IR history for {path}")
            self.history[i] = past
        self.history.flush()

    def __len__(self):
        return len(self.current)

    def __getitem__(self, ids):
        indices = ids.numpy() if isinstance(ids, torch.Tensor) else ids
        past = torch.from_numpy(self.history[indices]) * 255.
        return torch.cat((self.current[ids].float(), past), dim=1)


def load(archive, split, temporal_dir=None):
    expected = {"train": (863, 919), "val": (99, 105), "test": (121, 124)}[split]
    prefix = f"datasets/single_frame/ir/{split}/images/"
    names = sorted(n for n in archive.namelist() if n.startswith(prefix) and n.endswith(".png"))
    images = torch.empty((len(names), 1, SIZE, SIZE), dtype=torch.uint8)
    labels = {}
    for i, name in enumerate(names):
        with Image.open(io.BytesIO(archive.read(name))) as im:
            if im.mode != "L" or im.size != (SIZE, SIZE):
                raise ValueError(f"Unexpected native image format for {name}")
            images[i, 0].copy_(torch.from_numpy(np.array(im)))
        label = name.replace("/images/", "/labels/TD_bbox/yolo/")[:-4] + ".txt"
        labels[str(i)] = [list(map(float, row.split()[1:5]))
                          for row in archive.read(label).decode().splitlines() if row.strip()]
    if (len(images), sum(map(len, labels.values()))) != expected:
        raise ValueError(f"Unexpected course split: {split}")
    if temporal_dir is not None:
        images = TemporalIR(images, archive, names, temporal_dir)
    return images, labels


def transfer_detector(model, weights, layers):
    head = {layer + "." + suffix for layer in layers for suffix in ("weight", "bias")}
    if not head.issubset(weights):
        raise ValueError("Unexpected source predictor")
    for key in head:
        del weights[key]
    result = model.load_state_dict(weights, strict=False)
    missing = {k for k in result.missing_keys if not k.endswith(".num_batches_tracked")}
    if missing != head or result.unexpected_keys:
        raise ValueError(f"Unexpected source detector weights: {result}")


def build(name, initialize_transfer=True, weights_dir=None):
    if name == "detr_r50_transfer":
        from transformers import DetrConfig, DetrForObjectDetection
        source = "facebook/detr-resnet-50"
        config = DetrConfig.from_pretrained(source, revision="no_timm")
        config.use_pretrained_backbone = False
        if initialize_transfer:
            model = DetrForObjectDetection.from_pretrained(source, config=config, revision=config._commit_hash or "no_timm")
            head = model.class_labels_classifier
            model.class_labels_classifier = torch.nn.Linear(head.in_features, 2)
            model._init_weights(model.class_labels_classifier)
            model.config.num_labels = 1
            return model
        config.num_labels = 1
        return DetrForObjectDetection(config)
    if name == "yolo11l_transfer":
        from ultralytics import YOLO, __version__
        from ultralytics.cfg import get_cfg
        from ultralytics.nn.tasks import DetectionModel
        if __version__ != "8.3.200":
            raise ValueError("Install ultralytics==8.3.200 for this protocol")
        model = DetectionModel("yolo11l.yaml", nc=1, verbose=False)
        if initialize_transfer:
            weights_dir.mkdir(parents=True, exist_ok=True)
            source = YOLO(str(weights_dir/"yolo11l.pt")).model
            model.load(source)
        model.args = get_cfg()
        return model
    if name in TRANSFER:
        model = build(VARIANTS[name])
        if initialize_transfer:
            weights, layers = TRANSFER[name]
            transfer_detector(model, weights.get_state_dict(progress=True, check_hash=True), layers)
        return model
    if name == "yolo_3ir":
        model = build("yolo")
        first = model.stem[0][0]
        conv = torch.nn.Conv2d(3, first.out_channels, first.kernel_size,
                               stride=first.stride, padding=first.padding, bias=False)
        with torch.no_grad():
            conv.weight.zero_()
            conv.weight[:, :1].copy_(first.weight)
        model.stem[0][0] = conv
        return model
    if name in TV:
        options = dict(weights=None, weights_backbone=None, num_classes=1 if name in ("fcos", "retina") else 2)
        if name == "ssd":
            model = TV[name](**options, detections_per_img=12, score_thresh=0.)
            model.transform.fixed_size = (SIZE, SIZE)
        else:
            if name == "faster":
                options.update(box_detections_per_img=12, box_score_thresh=0.)
            else:
                options.update(detections_per_img=12, score_thresh=0.)
            model = TV[name](**options, min_size=SIZE, max_size=SIZE)
        return model
    constructors = {"cnn": cnn.BoxNet, "yolo": lambda: yolo.TinyYOLO(width_factor=2),
                    "detr": lambda: detr.CompactDETR(image_size=SIZE),
                    "sparse": sparse.CompactSparseRCNN, "unet": keypoints.CenterUNet,
                    "corner": keypoints.PairedCorners}
    return constructors[name]()


def rgb(images):
    return list(images.float().div(255.).expand(-1, 3, -1, -1).unbind())


def detr_pixels(images):
    pixels = images.float() / 255.
    mean = pixels.new_tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std = pixels.new_tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    return (pixels - mean) / std


def loss_for(name, model, images, labels):
    device = images.device
    if name == "hf_detr":
        targets = [{"boxes": torch.as_tensor(row, dtype=torch.float32, device=device).reshape(-1, 4),
                    "class_labels": torch.zeros(len(row), device=device, dtype=torch.long)} for row in labels]
        return model(pixel_values=detr_pixels(images), labels=targets).loss
    indexed = {str(i): row for i, row in enumerate(labels)}
    if name in TV:
        targets = []
        for row in labels:
            b = torch.tensor(row, dtype=torch.float32, device=device).reshape(-1, 4)
            targets.append({"boxes": ops.box_convert(b, "cxcywh", "xyxy") * SIZE,
                            "labels": torch.full((len(b),), int(name not in ("fcos", "retina")), device=device, dtype=torch.long)})
        return sum(model(rgb(images), targets).values())
    if name == "yolo11l":
        rows = [[i, 0, *box] for i, row in enumerate(labels) for box in row]
        target = torch.tensor(rows, dtype=torch.float32, device=device).reshape(-1, 6)
        batch = dict(img=images.float().div(255).expand(-1, 3, -1, -1).contiguous(),
                     batch_idx=target[:, 0], cls=target[:, 1:2], bboxes=target[:, 2:])
        losses, _ = model.loss(batch)
        return losses.sum() / len(images)
    out = model(images)
    if name == "cnn":
        return cnn.training_loss(out, *(t.to(device) for t in cnn.make_targets(indexed, grid=SIZE//8)))
    if name == "yolo":
        heads, boxes = yolo.make_targets(indexed, grids=(SIZE//16, SIZE//32))
        return yolo.loss_fn(out, [t.to(device) for t in heads], boxes.to(device))
    if name in ("unet", "corner"):
        targets = keypoints.targets(indexed, name == "corner", grid=SIZE//4)
        return keypoints.loss_fn(out, *(v.to(device) for v in targets))
    targets = [torch.tensor(row, dtype=torch.float32, device=device).reshape(-1, 4) for row in labels]
    stages = [out] if name == "detr" else out
    return sum(detr.set_loss(logits, boxes, targets) for logits, boxes in stages) / len(stages)


@torch.no_grad()
def predict(name, model, images, device):
    if name == "hf_detr":
        model.eval()
        preds = {}
        for start in range(0, len(images), 2):
            out = model(pixel_values=detr_pixels(images[start:start+2].to(device)))
            scores = out.logits.softmax(-1)[..., 0]
            for i, score in enumerate(scores):
                keep = score.argsort(descending=True)[:12]
                preds[str(start+i)] = torch.cat((score[keep, None], out.pred_boxes[i, keep]), dim=1).cpu().tolist()
        return preds
    if name in ("corner", "unet"):
        return keypoints.predict(model, images, 2)
    if name == "yolo11l":
        model.eval()
        predictions = {}
        for start in range(0, len(images), 2):
            x = images[start:start+2].to(device).float().div(255).expand(-1, 3, -1, -1).contiguous()
            decoded, _ = model(x)
            for i, row in enumerate(decoded.transpose(1, 2)):
                boxes = ops.box_convert(row[:, :4], "cxcywh", "xyxy").clamp(0, SIZE)
                scores = row[:, 4].contiguous()
                valid = (boxes[:, 2:] > boxes[:, :2]).all(dim=1)
                boxes, scores = boxes[valid].contiguous(), scores[valid]
                keep = ops.nms(boxes, scores, 0.45)[:12]
                coords = ops.box_convert(boxes[keep] / SIZE, "xyxy", "cxcywh")
                predictions[str(start+i)] = torch.cat((scores[keep, None], coords), dim=1).cpu().tolist()
        return predictions
    if name not in TV:
        return {"cnn": cnn, "detr": detr, "sparse": sparse, "yolo": yolo}[name].predict(model, images, 2, device)
    model.eval()
    preds = {}
    for start in range(0, len(images), 2):
        detections = model(rgb(images[start:start+2].to(device)))
        for i, result in enumerate(detections):
            coords = ops.box_convert(result["boxes"].cpu() / SIZE, "xyxy", "cxcywh")
            valid = (coords[:, 2:] > 0).all(dim=1)
            scores = result["scores"].cpu()[:, None]
            preds[str(start+i)] = torch.cat((scores, coords), dim=1)[valid][:12].tolist()
    return preds


def save_atomic(path, value):
    tmp = path.with_suffix(".tmp")
    if path.suffix == ".pt":
        torch.save(value, tmp)
    else:
        tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def run(args, folder):
    device = args.device
    if not (torch.backends.mps.is_available() if device == "mps" else torch.cuda.is_available()):
        raise RuntimeError(f"GPU unavailable: {device}. Run in your GPU-enabled local terminal.")
    protocol = dict(model=args.model, input=SIZE, device=device, seed=SEED,
                    effective_batch=24, microbatch=2, epochs=args.epochs, patience=12,
                    weights="random initialization", torch=str(torch.__version__))
    if args.model == "fcos_transfer":
        protocol["weights"] = "torchvision FCOS_ResNet50_FPN_Weights.COCO_V1 except TD logits"
    elif args.model == "detr_r50_transfer":
        protocol["weights"] = "facebook/detr-resnet-50 no_timm COCO except TD logits"
    elif args.model == "yolo11l_transfer":
        protocol["weights"] = "Ultralytics YOLO11l COCO yolo11l.pt, single TD class"
    elif args.model in TRANSFER:
        protocol["weights"] = f"torchvision {TRANSFER[args.model][0]} except TD predictor"
    if args.model == "yolo_3ir":
        protocol["inputs"] = ["PNG T", "float32 IR T-1h", "float32 IR T-2h"]
    family = VARIANTS.get(args.model, args.model)
    done = folder/"completed.json"
    if done.exists():
        if json.loads(done.read_text())["protocol"] != protocol:
            raise ValueError("Output contains a different protocol.")
        print("Already complete", folder, flush=True)
        return
    if device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    hardware = (torch.cuda.get_device_name() if device == "cuda" else
                (getattr(torch.backends.mps, "get_name", lambda: "Apple GPU (MPS)")()))
    save_atomic(folder/"environment.json", dict(system=platform.platform(), python=platform.python_version(),
                gpu=hardware, device=device, torch=str(torch.__version__), torchvision=str(torchvision.__version__)))
    torch.manual_seed(SEED)
    state = folder/"latest.pt"
    temporal_dir = folder if args.model == "yolo_3ir" else None
    with ZipFile(args.archive) as archive:
        train, labels = load(archive, "train", temporal_dir)
        val, truth = load(archive, "val", temporal_dir)
    model = build(args.model, initialize_transfer=not state.exists(), weights_dir=folder.parent/"weights").to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0002, weight_decay=.0001)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=.5, patience=4)
    history, best, best_epochs = [], {"center": -1., "box": -1.}, {"center": 0, "box": 0}
    if state.exists():
        checkpoint = torch.load(state, map_location="cpu", weights_only=True)
        if checkpoint["protocol"] != protocol:
            raise ValueError("Checkpoint configuration differs.")
        model.load_state_dict(checkpoint["weights"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        history, best, best_epochs = (checkpoint[k] for k in ("history","best","best_epochs"))
        del checkpoint
    print(f"{args.model}: native 640, {len(train)} train, {len(val)} val, starting after epoch {len(history)}", flush=True)
    while len(history) < args.epochs:
        if len(history) >= 24 and len(history) - max(best_epochs.values()) >= 12:
            break
        epoch = len(history) + 1
        torch.manual_seed(SEED + epoch)
        order = torch.randperm(len(train), generator=torch.Generator().manual_seed(SEED+epoch))
        started = time.monotonic()
        total = 0.
        model.train()
        for group_no, group in enumerate(order.split(24), 1):
            optimizer.zero_grad(set_to_none=True)
            # Distribute the final odd group without a singleton BatchNorm batch.
            for ids in torch.tensor_split(group, max(1, len(group)//2)):
                loss = loss_for(family, model, train[ids].to(device), [labels[str(i)] for i in ids.tolist()])
                (loss * (len(ids)/len(group))).backward()
                scalar = loss.detach().item()
                if not math.isfinite(scalar):
                    raise ArithmeticError("Nonfinite training loss")
                total += scalar * len(ids)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
            optimizer.step()
            if group_no % 10 == 0:
                print(f"{args.model} epoch {epoch} step {group_no}/36", flush=True)
        predictions = predict(family, model, val, device)
        metrics = evaluate_detections(truth, predictions)
        values = {"center": metrics["center_ap_3deg"], "box": metrics["box_ap"]["0.5"]}
        for task, score in values.items():
            if score > best[task]:
                best[task], best_epochs[task] = score, epoch
                save_atomic(folder/f"best-{task}.pt", {"epoch": epoch, "protocol": protocol, "weights": model.state_dict()})
                save_atomic(folder/f"best-{task}-predictions.json", predictions)
        scheduler.step(sum(values.values())/2)
        history.append(dict(epoch=epoch, train_loss=total/len(train), metrics=metrics,
                            seconds=time.monotonic()-started))
        save_atomic(state, dict(protocol=protocol, weights=model.state_dict(), optimizer=optimizer.state_dict(),
                                scheduler=scheduler.state_dict(), history=history, best=best, best_epochs=best_epochs))
        save_atomic(folder/"validation.json", history)
        print(f"{args.model} epoch {epoch}/{args.epochs}: {values}", flush=True)
    save_atomic(done, dict(protocol=protocol, epochs_completed=len(history), best=best, best_epochs=best_epochs))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--model", required=True, choices=(*MODELS, *VARIANTS))
    parser.add_argument("--device", choices=("mps", "cuda"), default="mps")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=60)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("epochs must be positive")
    folder = args.output / args.model
    folder.mkdir(parents=True, exist_ok=True)
    with (folder/".lock").open("a") as lock:
        if os.name == "nt":
            import msvcrt
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args, folder)

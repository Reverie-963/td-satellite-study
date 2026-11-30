"""Package completed Task 1–3 runs and verify/re-score all three bundles on the Mac."""
import argparse
import csv
import hashlib
import json
import math
import os
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path
from zipfile import ZipFile

from detection_metrics import center_errors_at_threshold, evaluate_detections, _percentile

MODELS = ("fcos_transfer", "faster_transfer", "yolo11l_transfer")
ROLE_MODELS = {
    "legion": ("faster_transfer", "detr_r50_transfer", "yolo", "yolo_3ir"),
    "teammate": ("unet", "corner", "ssd", "cnn"),
}
RUN_MODELS = (*MODELS, "retina_transfer", *ROLE_MODELS["legion"][1:], *ROLE_MODELS["teammate"])
COURSE_INPUTS = "e2271d1dd1fe60c40398238e801c964b51831d981abf05a6d97459705db4c1e7"
FILES = ("environment.json", "completed.json", "validation.json", "best-center.pt", "best-box.pt",
         "best-center-predictions.json", "best-box-predictions.json")


def fingerprint_and_truth(path):
    digest = hashlib.sha256()
    truth = {}
    with ZipFile(path) as archive:
        for split, scenes, targets in (("train", 863, 919), ("val", 99, 105)):
            prefix = f"datasets/single_frame/ir/{split}/images/"
            names = sorted(n for n in archive.namelist() if n.startswith(prefix) and n.endswith(".png"))
            target_count = 0
            for i, image in enumerate(names):
                label = image.replace("/images/", "/labels/TD_bbox/yolo/")[:-4] + ".txt"
                for name in (image, label):
                    info = archive.getinfo(name)
                    digest.update(f"{name}\t{info.file_size}\t{info.CRC}\n".encode())
                boxes = [list(map(float, line.split()[1:5])) for line in
                         archive.read(label).decode().splitlines() if line.strip()]
                target_count += len(boxes)
                if split == "val":
                    truth[str(i)] = boxes
            if (len(names), target_count) != (scenes, targets):
                raise ValueError(f"Unexpected course split: {split}")
    if digest.hexdigest() != COURSE_INPUTS:
        raise ValueError("Course train/val input names, sizes or CRCs differ from the reference")
    return digest.hexdigest(), truth


def sha(stream):
    h = hashlib.sha256()
    for chunk in iter(lambda: stream.read(1024 * 1024), b""):
        h.update(chunk)
    return h.hexdigest()


def check_run(done, history, model):
    protocol = done["protocol"]
    expected = dict(model=model, input=640, effective_batch=24, microbatch=2, epochs=60,
                    patience=12, seed=20261129)
    if any(protocol.get(k) != v for k, v in expected.items()):
        raise ValueError(f"Incompatible training configuration for {model}")
    weights = protocol.get("weights", "")
    if (model.endswith("_transfer") and "COCO" not in weights) or (
            not model.endswith("_transfer") and weights != "random initialization"):
        raise ValueError(f"Unexpected initialization for {model}")
    if model == "yolo_3ir" and protocol.get("inputs") != ["PNG T", "float32 IR T-1h", "float32 IR T-2h"]:
        raise ValueError("Unexpected historical inputs")
    n = done["epochs_completed"]
    if not 24 <= n <= 60 or [r["epoch"] for r in history] != list(range(1, n+1)):
        raise ValueError(f"Incomplete training history for {model}")
    if n < 60 and n - max(done["best_epochs"].values()) < 12:
        raise ValueError(f"Early stop criterion not met for {model}")


def pack(args):
    folder = args.folder.resolve()
    model = folder.name
    if model not in RUN_MODELS:
        raise ValueError(f"Expected one of {RUN_MODELS}")
    done = json.loads((folder/"completed.json").read_bytes())
    check_run(done, json.loads((folder/"validation.json").read_bytes()), model)
    fingerprint, _ = fingerprint_and_truth(args.archive)
    args.out.mkdir(parents=True, exist_ok=True)
    hashes = {}
    with tempfile.NamedTemporaryFile(dir=args.out, delete=False) as tmp:
        path = Path(tmp.name)
    try:
        with ZipFile(path, "w") as bundle:
            for name in FILES:
                with (folder/name).open("rb") as f:
                    hashes[name] = sha(f)
                bundle.write(folder/name, name)
            bundle.writestr("manifest.json", json.dumps(dict(model=model, inputs=fingerprint,
                                                              sha256=hashes)))
        dest = args.out / f"{model}.zip"
        os.replace(path, dest)
        print(dest)
    finally:
        path.unlink(missing_ok=True)


def metrics_match(a, b):
    if isinstance(a, dict):
        return isinstance(b, dict) and a.keys() == b.keys() and all(metrics_match(v, b[k]) for k, v in a.items())
    if isinstance(a, float) and isinstance(b, (float, int)):
        return math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-9)
    return a == b


def collect(args):
    fingerprint, truth = fingerprint_and_truth(args.archive)
    rows, errors = [], {}
    selected = getattr(args, "models", MODELS)
    if len(set(selected)) != len(selected):
        raise ValueError("A model may only appear once in a comparison")
    for model in selected:
        with ZipFile(args.inbox/f"{model}.zip") as bundle:
            manifest = json.loads(bundle.read("manifest.json"))
            if manifest["model"] != model or manifest["inputs"] != fingerprint:
                raise ValueError(f"Dataset or model mismatch: {model}")
            if sorted(bundle.namelist()) != sorted((*FILES, "manifest.json")):
                raise ValueError(f"Unexpected files: {model}")
            for name in FILES:
                with bundle.open(name) as f:
                    if sha(f) != manifest["sha256"][name]:
                        raise ValueError(f"Checksum mismatch: {model}/{name}")
            done = json.loads(bundle.read("completed.json"))
            history = json.loads(bundle.read("validation.json"))
            check_run(done, history, model)
            env = json.loads(bundle.read("environment.json"))
            row = dict(model=model, gpu=env["gpu"], epochs=done["epochs_completed"])
            for checkpoint in ("center", "box"):
                preds = json.loads(bundle.read(f"best-{checkpoint}-predictions.json"))
                if set(preds) != set(truth):
                    raise ValueError(f"Missing validation predictions for {model}")
                m = evaluate_detections(truth, preds)
                epoch = done["best_epochs"][checkpoint]
                if not metrics_match(history[epoch-1]["metrics"], m):
                    raise ValueError(f"Validation replay mismatch for {model} epoch {epoch}")
                if checkpoint == "center":
                    op = m["operating_point"]
                    errors[model] = center_errors_at_threshold(truth, preds, op["score_threshold"])
                    row.update(epoch=epoch, center_AP3=m["center_ap_3deg"], recall=op["recall"],
                               hits=op["tp"], targets=m["n_targets"], fp=op["fp"], fpi=op["fpi"],
                               mean_km=op["mean_km"], median_km=op["median_km"], p90_km=op["p90_km"],
                               box_AP02=m["box_ap"]["0.2"], box_AP05=m["box_ap"]["0.5"])
                else:
                    row.update(box_best_epoch=epoch, box_best_AP05=m["box_ap"]["0.5"])
                    row.update({f"box_best_AP0{i}": m["box_ap"][str(i/10)] for i in (2, 3, 4)})
            center_metrics = history[done["best_epochs"]["center"]-1]["metrics"]
            row.update({f"recall_at_{budget}_FPI": rate for budget, rate in center_metrics["center_froc"].items()})
            rows.append(row)
    common = set.intersection(*(set(group) for group in errors.values()))
    for row in rows:
        ds = sorted(errors[row["model"]][i] for i in common)
        row.update(common_hits=len(ds), common_mean_km=statistics.mean(ds) if ds else None,
                   common_median_km=statistics.median(ds) if ds else None,
                   common_p90_km=_percentile(ds, .9) if ds else None)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(args.out)


def train(args):
    fingerprint_and_truth(args.archive)
    args.runs.mkdir(parents=True, exist_ok=True)
    script = Path(__file__).resolve().with_name("train_native.py")
    env = os.environ.copy()
    env["PYTORCH_ENABLE_MPS_FALLBACK"] = "0"
    cmd = [sys.executable, "-u", str(script), str(args.archive.resolve()), "--model", args.model,
           "--device", args.device, "--output", str(args.runs.resolve())]
    with (args.runs/(args.model + ".log")).open("a", encoding="utf-8") as log:
        with subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT) as proc:
            for line in proc.stdout:
                message = line.decode("utf-8", errors="replace")
                log.write(message)
                log.flush()
                print(message, end="", flush=True)
            if proc.wait():
                raise SystemExit(proc.returncode)
    args.folder = args.runs/args.model
    pack(args)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="cmd", required=True)
    for name, key in (("pack", "folder"), ("collect", "inbox")):
        p = commands.add_parser(name)
        for flag in ("archive", key, "out"):
            p.add_argument("--" + flag, type=Path, required=True)
        if name == "collect":
            p.add_argument("--models", nargs="+", choices=RUN_MODELS, default=MODELS)
    t = commands.add_parser("train")
    t.add_argument("--model", choices=RUN_MODELS, required=True)
    t.add_argument("--device", choices=("mps", "cuda"), required=True)
    for key in ("archive", "runs", "out"):
        t.add_argument("--"+key, type=Path, required=True)
    args = cli.parse_args()
    {"pack": pack, "collect": collect, "train": train}[args.cmd](args)

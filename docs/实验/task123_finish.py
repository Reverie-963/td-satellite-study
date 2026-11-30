"""Run a workstation's queue, freeze validation selection, or score the held-out year."""
import argparse
import csv
import json
import os
import statistics
import subprocess
import sys
import tempfile
from argparse import Namespace
from pathlib import Path
from zipfile import ZipFile

from detection_metrics import center_errors_at_threshold, evaluate_detections, _percentile
from three_device_results import COURSE_INPUTS, ROLE_MODELS, RUN_MODELS, collect, sha

HERE = Path(__file__).resolve().parent


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as stream:
        tmp = Path(stream.name)
        json.dump(data, stream, ensure_ascii=False, indent=2, allow_nan=False)
    os.replace(tmp, path)


def file_hash(path):
    with path.open("rb") as stream:
        return sha(stream)


def queue(args):
    failed = []
    for name in ROLE_MODELS[args.role]:
        bundle = args.inbox / (name + ".zip")
        try:
            if not bundle.exists():
                subprocess.run([sys.executable, str(HERE/"three_device_results.py"), "train",
                                "--model", name, "--archive", str(args.archive), "--device", args.device,
                                "--runs", str(args.runs), "--out", str(args.inbox)], check=True)
            collect(Namespace(models=[name], inbox=args.inbox, archive=args.archive,
                              out=args.inbox/"metrics"/(name + ".csv")))
            print("VERIFIED", name, file_hash(bundle), flush=True)
        except Exception as exc:
            print(f"FAILED {name}: {exc}", file=sys.stderr, flush=True)
            failed.append(name)
    if failed:
        raise SystemExit("Repair and resume: " + ", ".join(failed))


def freeze(args):
    dest = args.out/"validation.csv"
    collect(Namespace(models=RUN_MODELS, inbox=args.inbox, archive=args.archive, out=dest))
    with dest.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    entries = {}
    for name in RUN_MODELS:
        path = args.inbox/(name + ".zip")
        with ZipFile(path) as bundle:
            done = json.loads(bundle.read("completed.json"))
            h = json.loads(bundle.read("validation.json"))
            best = done["best_epochs"]
            threshold = h[best["center"]-1]["metrics"]["operating_point"]["score_threshold"]
            entries[name] = dict(bundle_sha256=file_hash(path), epochs=best, center_threshold=threshold)
    plan = dict(split="test", year=2025, course_inputs=COURSE_INPUTS, archive_sha256=file_hash(args.archive),
                center_choice=max(rows, key=lambda r: float(r["center_AP3"]))["model"],
                box_choice=max(rows, key=lambda r: float(r["box_best_AP05"]))["model"], models=entries)
    path = args.out/"freeze.json"
    if path.exists() and json.loads(path.read_bytes()) != plan:
        raise ValueError("Existing freeze differs; preserve the original and resolve provenance.")
    write_json(path, plan)
    print("FROZEN", path, file_hash(path))


def test(args):
    import torch
    from train_native import VARIANTS, build, load, predict

    plan = json.loads(args.freeze.read_bytes())
    freeze_hash = file_hash(args.freeze)
    if (set(plan["models"]) != set(RUN_MODELS) or plan["course_inputs"] != COURSE_INPUTS
            or plan["split"] != "test" or plan["archive_sha256"] != file_hash(args.archive)):
        raise ValueError("Frozen run and course archive must match")
    if args.device == "cuda":
        if not torch.cuda.is_available():
            raise ValueError("CUDA unavailable")
        torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = False
    elif not torch.backends.mps.is_available():
        raise ValueError("MPS unavailable")
    args.out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.out) as scratch, ZipFile(args.archive) as course:
        images, truth = load(course, "test")
        errors, summaries = {}, {}
        for name in RUN_MODELS:
            spec = plan["models"][name]
            cache = args.out/(name + ".json")
            if cache.exists():
                record = json.loads(cache.read_bytes())
                if record["freeze_sha256"] != freeze_hash or record["model"] != name:
                    raise ValueError(f"Incompatible saved test predictions: {name}")
            else:
                path = args.inbox/(name + ".zip")
                if file_hash(path) != spec["bundle_sha256"]:
                    raise ValueError(f"Frozen bundle changed: {name}")
                source = images
                if name == "yolo_3ir":
                    source, _ = load(course, "test", Path(scratch))
                model = build(name, initialize_transfer=False).to(args.device)
                preds = {}
                with ZipFile(path) as bundle:
                    for kind in ("center", "box"):
                        if kind == "box" and spec["epochs"]["box"] == spec["epochs"]["center"]:
                            preds["box"] = preds["center"]
                            break
                        with bundle.open(f"best-{kind}.pt") as stream:
                            weights = torch.load(stream, map_location="cpu", weights_only=True)
                        if weights["epoch"] != spec["epochs"][kind] or weights["protocol"]["model"] != name:
                            raise ValueError(f"Frozen checkpoint mismatch: {name}/{kind}")
                        model.load_state_dict(weights["weights"])
                        del weights
                        preds[kind] = predict(VARIANTS.get(name, name), model, source, args.device)
                del source, model
                record = dict(model=name, freeze_sha256=freeze_hash, predictions=preds)
                write_json(cache, record)
            preds = record["predictions"]
            if any(set(preds[k]) != set(truth) for k in ("box", "center")):
                raise ValueError(f"Incomplete test predictions: {name}")
            threshold = spec["center_threshold"]
            cutoff = float("inf") if threshold is None else threshold
            center = evaluate_detections(truth, preds["center"], score_threshold=cutoff)
            box = evaluate_detections(truth, preds["box"])
            errors[name] = center_errors_at_threshold(truth, preds["center"], threshold)
            summaries[name] = dict(center_ap_3deg=center["center_ap_3deg"], center_froc=center["center_froc"],
                                   operating_point=center["operating_point"], box_ap=box["box_ap"])
            fixed = {scene: [[score, x, y, 5/70, 5/70] for score, x, y, _, _ in rows]
                     for scene, rows in preds["box"].items()}
            summaries[name]["fixed_5deg_box_ap"] = evaluate_detections(truth, fixed)["box_ap"]
        common = set.intersection(*(set(values) for values in errors.values()))
        for name, values in errors.items():
            ds = sorted(values[k] for k in common)
            summaries[name]["common_location_km"] = dict(n=len(ds), mean=statistics.mean(ds) if ds else None,
                                                         median=statistics.median(ds) if ds else None,
                                                         p90=_percentile(ds, .9) if ds else None)
            matched = sorted(set(values) & set(errors["unet"]))
            summaries[name]["paired_with_unet_km"] = {
                "n": len(matched),
                "model_mean": statistics.mean(values[k] for k in matched) if matched else None,
                "unet_mean": statistics.mean(errors["unet"][k] for k in matched) if matched else None,
            }
        path = args.out/"test-summary.json"
        write_json(path, dict(year=2025, scenes=len(truth), targets=sum(map(len, truth.values())),
                              freeze_sha256=freeze_hash, center_choice=plan["center_choice"],
                              box_choice=plan["box_choice"], models=summaries))
        print("SCORED", path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="action", required=True)
    for label in ("queue", "freeze", "test"):
        p = subs.add_parser(label)
        for key in ("archive", "inbox"):
            p.add_argument("--"+key, required=True, type=Path)
        if label != "freeze":
            p.add_argument("--device", required=True, choices=("cuda", "mps"))
        if label == "queue":
            p.add_argument("--role", choices=ROLE_MODELS, required=True)
            p.add_argument("--runs", type=Path, required=True)
        else:
            p.add_argument("--out", type=Path, required=True)
        if label == "test":
            p.add_argument("--freeze", type=Path, required=True)
    args = parser.parse_args()
    {"queue": queue, "freeze": freeze, "test": test}[args.action](args)


if __name__ == "__main__":
    main()

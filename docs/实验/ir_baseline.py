"""Evaluate a fixed, training-free IR local-contrast detector on the validation set.

Usage: python ir_baseline.py /path/to/datasets.zip
Requires numpy and Pillow. Reads images directly from the course archive.
"""
import argparse
import io
import json
from itertools import groupby
from math import asin, cos, degrees, radians, sin, sqrt
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image, ImageFilter

PREFIX = "datasets/single_frame/ir/val"


def peaks(image):
    gray = image.convert("L").resize((160, 160), Image.Resampling.BOX)
    inner = np.asarray(gray.filter(ImageFilter.GaussianBlur(2)), dtype=float)
    outer = np.asarray(gray.filter(ImageFilter.GaussianBlur(8)), dtype=float)
    scores = inner - outer
    yy, xx = np.ogrid[:160, :160]
    out = []
    for _ in range(12):
        y, x = np.unravel_index(np.argmax(scores), scores.shape)
        out.append((float(scores[y, x]), (x + 0.5) / 160, (y + 0.5) / 160))
        scores[(yy-y)**2 + (xx-x)**2 <= 7**2] = -np.inf
    return out


def central_angle(x1, y1, x2, y2):
    lat1, lat2 = radians(55-70*y1), radians(55-70*y2)
    a = sin((lat1-lat2)/2)**2 + cos(lat1)*cos(lat2)*sin(radians(70*(x1-x2))/2)**2
    return degrees(2*asin(min(1, sqrt(a))))


def evaluate(archive):
    detections, truth = [], {}
    with ZipFile(archive) as z:
        images = sorted(n for n in z.namelist() if n.startswith(PREFIX+"/images/") and n.endswith(".png"))
        for frame, name in enumerate(images):
            with Image.open(io.BytesIO(z.read(name))) as img:
                detections.extend((score, frame, x, y) for score, x, y in peaks(img))
            label = name.replace("/images/", "/labels/TD_center/yolo/")[:-4]+".txt"
            truth[frame] = [tuple(map(float, line.split())) for line in z.read(label).decode().splitlines() if line.strip()]
    matched = {frame: set() for frame in truth}
    total = sum(map(len, truth.values()))
    tp = fp = 0
    curve = [(0., 0., 0.)]
    for _, group in groupby(sorted(detections, key=lambda d: -d[0]), key=lambda d: d[0]):
        for score, frame, x, y in group:
            candidates = [(central_angle(x,y,*pt),i) for i,pt in enumerate(truth[frame]) if i not in matched[frame]]
            if candidates and min(candidates)[0] < 3:
                matched[frame].add(min(candidates)[1])
                tp += 1
            else:
                fp += 1
        curve.append((tp/total, tp/(tp+fp), fp/len(images)))
    rec, prec, fpi = np.asarray(curve).T
    ap = np.mean([max(prec[rec>=r], default=0.) for r in np.linspace(0,1,101)])
    return {"split":"val","frames":len(images),"targets":total,"center_AP_3deg":round(float(ap),5),
            "FROC_sensitivity":{str(k):round(float(max(rec[fpi<=k])),5) for k in (.25,.5,1,2,4)}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="Local path to the course datasets.zip archive")
    args = parser.parse_args()
    print(json.dumps(evaluate(args.archive), indent=2))

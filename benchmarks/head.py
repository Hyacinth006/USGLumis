"""Evaluate the frozen HC18 head on two disjoint source names in the biometry archive."""

import argparse
import csv
import hashlib
import io
import json
import zipfile
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from reference_models import (
    circumference,
    largest_component,
    load_checkpoint,
    predict_probs,
    restore,
)

from usglumis import assess

BASE = "MultiCentre-Fetal-Biometry-2025/"
PIPE = "hc18-head-v1"


def archive(path):
    z = zipfile.ZipFile(path)
    if BASE + "README-general.md" in z.namelist():
        return z
    return zipfile.ZipFile(z.open(BASE[:-1] + ".zip"))


def reference(row, shape):
    axes = np.array(
        [
            [[float(row[f"{d}_{i}_{k}"]) for k in "xy"] for i in (1, 2)]
            for d in ("ofd", "bpd")
        ]
    )
    u, v = axes[:, 1] - axes[:, 0]
    a, b = np.linalg.norm(u) / 2, np.linalg.norm(v) / 2
    if not (np.isfinite(axes).all() and min(a, b) > 0):
        raise ValueError("invalid or missing endpoints")
    angle = np.degrees(np.arctan2(u[1], u[0]))
    ctr = axes.mean(axis=(0, 1))
    mask = np.zeros(shape, np.uint8)
    cv2.ellipse(mask, (tuple(ctr), (2 * a, 2 * b), angle), 1, -1)
    h = ((a - b) / (a + b)) ** 2
    perimeter = np.pi * (a + b) * (1 + 3 * h / (10 + np.sqrt(4 - 3 * h)))
    outside = bool((axes < 0).any() or (axes >= np.array(shape[::-1])).any())
    return mask > 0, float(perimeter), outside


def fingerprint(gray):
    return hashlib.sha256(
        np.asarray(gray.shape, dtype="<i8").tobytes() + gray.tobytes()
    ).hexdigest()


def run(args):
    torch.set_num_threads(args.threads)
    cv2.setNumThreads(1)
    z = archive(args.archive)
    net, _ = load_checkpoint(str(args.head))
    cal = json.loads(args.calibrator.read_text())
    args.out.mkdir(exist_ok=True, parents=True)
    for source in ("UCL", "FP"):
        for split in ("Test", "Train"):
            records = list(
                csv.DictReader(
                    io.StringIO(
                        z.read(BASE + f"annotations/{source}/Head_{split}.csv").decode(
                            "utf-8-sig"
                        )
                    )
                )
            )
            with (args.out / f"{source}_{split}.jsonl").open("w") as log:
                for i, row in enumerate(records):
                    name = row["image_name"]
                    image = z.read(BASE + f"images/{source}/Head/{name}")
                    gray = np.asarray(Image.open(io.BytesIO(image)).convert("L"))
                    prob = predict_probs(net, gray)
                    flip = predict_probs(net, gray[:, ::-1])[:, ::-1]
                    mask = largest_component(restore(prob, gray.shape) > 0).astype(bool)
                    result = assess(prob, mask, flip, calibrator=cal, pipeline=PIPE)
                    features = result["features"]
                    target, px, outside = reference(row, gray.shape)
                    hc = circumference(mask)
                    error = abs(hc - px)
                    scale = float(row["px_to_mm_rate"] or 0)
                    if source == "FP" and row["Algo"] not in ("", "AlokaFit"):
                        raise ValueError("unexpected device")
                    item = dict(
                        id=name,
                        group=row["SubjectID"] or name.split("_")[0],
                        family="Aloka" if row["Algo"] == "AlokaFit" else "Voluson",
                        digest=fingerprint(gray),
                        mask_sha256=result["mask_sha256"],
                        frozen=result["estimated_dice"],
                        decision=result["decision"],
                        outside=outside,
                        ref_px=px,
                        hc_px=hc,
                        ape=100 * error / px,
                        error_mm=error * scale if scale > 0 else None,
                        dice=float(
                            2 * (mask & target).sum() / (mask.sum() + target.sum())
                        ),
                        max_prob=float(prob.max()),
                        **features,
                    )
                    print(json.dumps(item, allow_nan=False), file=log, flush=True)
                    if (i + 1) % 100 == 0:
                        print(source, split, i + 1, flush=True)
            print(source, split, len(records), flush=True)
    with (args.out / "hc18_hashes.txt").open("w") as log:
        for name in z.namelist():
            if name.startswith(BASE + "images/HC18/Head/") and name.lower().endswith(
                (".jpg", ".jpeg", ".png")
            ):
                print(
                    fingerprint(
                        np.asarray(Image.open(io.BytesIO(z.read(name))).convert("L"))
                    ),
                    file=log,
                )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    for arg in ["archive", "head", "calibrator", "out"]:
        ap.add_argument("--" + arg, required=True, type=Path)
    ap.add_argument("--threads", type=int, default=2)
    run(ap.parse_args())

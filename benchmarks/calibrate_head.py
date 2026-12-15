"""Regenerate the local head calibrator from the original HC18 training files."""

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from analyze import HEAD
from head import PIPE, fingerprint
from PIL import Image
from reference_models import largest_component, load_checkpoint, predict_probs, restore

from usglumis import DegenerateMaskError, extract, fit


def run(args):
    torch.set_num_threads(args.threads)
    cv2.setNumThreads(1)
    with args.csv.open(encoding="utf-8-sig") as stream:
        truth = {
            r["filename"]: float(r["head circumference (mm)"])
            for r in csv.DictReader(stream)
        }
    net, _ = load_checkpoint(str(args.head))
    rows = []
    groups = []
    dice = []
    hashes = []
    for name, hc in sorted(truth.items()):
        src = args.data / name
        gray = np.asarray(Image.open(src).convert("L"))
        hashes.append(fingerprint(gray))
        ann = np.asarray(
            Image.open(src.with_name(src.stem + "_Annotation.png")).convert("L")
        )
        contours = cv2.findContours(
            (ann > 127).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE
        )[0]
        ell = cv2.fitEllipse(max(contours, key=cv2.contourArea))
        gt = np.zeros(gray.shape, np.uint8)
        cv2.ellipse(gt, ell, 1, -1)
        prob = predict_probs(net, gray)
        mask = largest_component(restore(prob, gray.shape) > 0).astype(bool)
        flip = predict_probs(net, gray[:, ::-1])[:, ::-1]
        try:
            rows.append(extract(prob, mask, flip))
        except DegenerateMaskError:
            continue
        dice.append(round(float(2 * (mask & gt).sum() / (mask.sum() + gt.sum())), 4))
        groups.append(str(round(hc, 2)))
        if len(rows) % 200 == 0:
            print(len(rows), flush=True)
    assert len(hashes) == 999
    print("Eligible", len(rows), "hard rejects", len(hashes) - len(rows))
    cal = fit(rows, dice, groups=groups, features=HEAD, pipeline=PIPE)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "hc18_fit_hashes.txt").write_text("\n".join(hashes) + "\n")
    (args.out / "head_local.json").write_text(
        json.dumps(cal, indent=2, allow_nan=False) + "\n"
    )
    print(cal["cv_spearman"], cal["thresholds"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    for key in ["data", "csv", "head", "out"]:
        ap.add_argument("--" + key, type=Path, required=True)
    ap.add_argument("--threads", type=int, default=2)
    run(ap.parse_args())

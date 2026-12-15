"""Collect paired predictions on the hip U-Net holdout. No oracle prompts."""

import argparse
import contextlib
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from analyze import HIP, load, predict, train
from PIL import Image
from reference_models import largest_component, load_checkpoint, predict_probs, restore
from sam_gate import check_final, selected_output
from segment_anything import SamPredictor, sam_model_registry

from usglumis import extract


def digest(a):
    return hashlib.sha256(
        np.asarray(a.shape, dtype="<i8").tobytes() + np.packbits(a).tobytes()
    ).hexdigest()


def prompt(mask):
    m = mask.astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, 8)
    if n < 2 or m.sum() < 50:
        raise ValueError("no prompt")
    y, x = np.where(lab == 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return np.array(
        [
            max(0, x.min() - 6),
            max(0, y.min() - 6),
            min(m.shape[1] - 1, x.max() + 6),
            min(m.shape[0] - 1, y.max() + 6),
        ],
        dtype=float,
    )


def run(args):
    torch.set_num_threads(args.threads)
    net, _ = load_checkpoint(str(args.hip))
    # Frozen patient split, indexed over patient IDs with both image and label.
    paired = sorted(
        {
            p.stem.split("_")[0]
            for p in args.data.glob("*.png")
            if not p.stem.endswith("_label")
            and p.with_name(p.stem + "_label.png").exists()
        }
    )
    assert len(paired) == 14
    subjects = {paired[i] for i in [1, 5, 9, 10]}
    if args.split and subjects != set(
        json.loads(args.split.read_text())["test_patients"]
    ):
        raise ValueError("unexpected patient split")
    files = [
        p
        for p in sorted(args.data.glob("*.png"))
        if not p.stem.endswith("_label") and p.stem.split("_")[0] in subjects
    ]
    assert len(files) == 55 and len(subjects) == 4
    args.out.mkdir(exist_ok=True, parents=True)
    for name, path in [
        ("hip", None),
        ("ultrasam", args.ultrasam),
        ("medsam", args.medsam),
    ]:
        if path:
            model = sam_model_registry["vit_b"](checkpoint=None)
            state = torch.load(path, map_location="cpu", weights_only=True)
            state = state.get("state_dict", state)
            missing, unexpected = model.load_state_dict(state, strict=False)
            print(name, missing, unexpected, flush=True)
            if missing:
                raise ValueError("incomplete checkpoint")
            pred = SamPredictor(model.eval())
        if args.verify:
            if not path:
                continue
            reference = load(args.out / f"{name}.jsonl", 55)
            fits = {
                g: train([r for r in reference if r["group"] != g], HIP, name)
                for g in subjects
            }
        with (
            contextlib.nullcontext()
            if args.verify
            else (args.out / f"{name}.jsonl").open("w")
        ) as log:
            for i, src in enumerate(files):
                image = Image.open(src)
                rgb = np.asarray(image.convert("RGB"))
                native = predict_probs(net, str(src))
                raw = restore(native, rgb.shape[:2]) > 0
                mask = largest_component(raw).astype(bool)
                prob = native
                conf = None
                if path:
                    pred.set_image(rgb)
                    logits, scores, _ = pred.predict(
                        box=prompt(raw), multimask_output=True, return_logits=True
                    )
                    if args.verify:
                        row = reference[i]
                        assert row["id"] == src.stem
                        cal = fits[row["group"]]
                        mask, res = check_final(
                            logits, scores, calibrator=cal, pipeline=name
                        )
                        score, decision = predict(row, cal)
                        assert res["mask_sha256"] == row["mask_sha256"]
                        assert (
                            abs(res["estimated_dice"] - score) < 1e-10
                            and res["decision"] == decision
                        )
                        if i == len(files) - 1:
                            print(name, "verified", len(files), flush=True)
                        continue
                    mask, prob, k = selected_output(logits, scores)
                    conf = float(scores[k])
                gt = (
                    Image.open(src.with_name(src.stem + "_label.png"))
                    .convert("RGB")
                    .resize(image.size, Image.NEAREST)
                )
                gt = np.abs(np.asarray(gt, dtype=int) - [0, 255, 0]).sum(-1) < 30
                assert gt.any() and mask.any()
                row = dict(
                    id=src.stem,
                    group=src.stem.split("_")[0],
                    sam_score=conf,
                    mask_sha256=digest(mask),
                    dice=float(2 * (gt & mask).sum() / (gt.sum() + mask.sum())),
                    max_prob=float(prob.max()),
                    **extract(prob, mask),
                )
                print(json.dumps(row, allow_nan=False), file=log, flush=True)
                if (i + 1) % 10 == 0:
                    print(name, i + 1, flush=True)
        if path:
            del model, pred, state


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", type=Path)
    for key in ["data", "hip", "ultrasam", "medsam", "out"]:
        ap.add_argument("--" + key, type=Path, required=True)
    ap.add_argument("--threads", type=int, default=3)
    ap.add_argument("--verify", action="store_true")
    run(ap.parse_args())

"""Exploratory negative control: scan suitability labels cannot validate mask Dice."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
from analyze import HIP, auc, load, train

from usglumis import assess


def scan_summary(counts, scores, labels):
    n = sum(sum(tier.values()) for tier in counts.values())
    if len(scores) != len(labels) or not 0 <= n - len(scores) <= sum(
        tier.get("reject", 0) for tier in counts.values()
    ):
        raise ValueError("inconsistent scan counts")
    return {
        "task": "scan quality only, no mask labels",
        "n": n,
        "scored_n": len(scores),
        "counts": counts,
        "hard_rejects": n - len(scores),
        "scan_auc": auc(np.array(scores), np.array(labels, dtype=bool)),
    }


def run(args):
    import torch
    from PIL import Image
    from reference_models import (
        largest_component,
        load_checkpoint,
        predict_probs,
        restore,
    )

    torch.set_num_threads(2)
    cal = train(load(args.cache / "hip.jsonl", 55), HIP, "hip")
    net, _ = load_checkpoint(str(args.hip))
    labels = []
    scores = []
    counts = {"standard": Counter(), "substandard": Counter()}
    for p in sorted(args.data.glob("*.json")):
        row = json.loads(p.read_text())
        bad = row["scan_quality"] != "Good Quality"
        gray = np.asarray(Image.open(p.with_suffix(".png")).convert("L"))
        prob = predict_probs(net, gray)
        m = largest_component(restore(prob, gray.shape) > 0).astype(bool)
        result = assess(prob, m, calibrator=cal, pipeline="hip")
        counts["substandard" if bad else "standard"][result["decision"]] += 1
        if result["estimated_dice"] is not None:
            scores.append(result["estimated_dice"])
            labels.append(bad)
    assert (
        sum(counts["standard"].values()) == 26
        and sum(counts["substandard"].values()) == 25
    )
    out = scan_summary(counts, scores, labels)
    args.out.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")
    print(out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    for key in ["data", "cache", "hip", "out"]:
        ap.add_argument("--" + key, type=Path, required=True)
    run(ap.parse_args())

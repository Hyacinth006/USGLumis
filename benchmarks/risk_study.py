"""Source-specific selection and independent group calibration."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
from analyze import auc, clusters, load, predict

from usglumis import calibrate_risk, risk_decision, select_quality


def representatives(rows, seed):
    rng = np.random.default_rng(seed)
    buckets = {}
    for g, r in zip(clusters(rows), rows):
        buckets.setdefault(g, []).append(r)
    return [bucket[rng.integers(len(bucket))] for bucket in buckets.values()]


def candidates(rows, nf=None):
    out = {
        k: np.array([r[k] for r in rows])
        for k in ("compactness", "fg_mean_prob", "lcc_ratio")
    }
    out["negative_entropy"] = np.array([-r["fg_entropy"] for r in rows])
    if nf:
        out["flip_dice"] = np.array([r["flip_dice"] for r in rows])
        out["full"] = np.array([r["frozen"] for r in rows])
        out["no_flip"] = np.array([predict(r, nf)[0] for r in rows])
    elif rows[0]["sam_score"] is not None:
        out["native"] = np.array([r["sam_score"] for r in rows])
    return out


def groups(rows):
    return [r["group"] for r in rows]


def failures(rows, cut=0.85):
    return np.array([r["dice"] < cut for r in rows])


def apply(rows, score, policy, pipe):
    keep = np.array(
        [risk_decision(s, policy=policy, pipeline=pipe) == "accept" for s in score]
    )
    k = int(failures(rows)[keep].sum())
    n = int(keep.sum())
    return {
        "n": len(rows),
        "kept": n,
        "failures": k,
        "risk": k / n if n else None,
        "coverage": n / len(rows),
    }


def stability(rows, nf):
    counts = Counter()
    for seed in range(100):
        sample = representatives(rows, seed)
        np.random.default_rng(seed + 100).shuffle(sample)
        sel = sample[: len(sample) // 3]
        bad = failures(sel)
        if bad.all() or not bad.any():
            counts["insufficient_classes"] += 1
            continue
        choice = select_quality(candidates(sel, nf), bad, groups=groups(sel))
        counts[choice["score"]] += 1
    return dict(counts)


def heads(root, src, nt, nv, nf):
    tr = load(root / f"{src}_Train.jsonl", nt)
    te = load(root / f"{src}_Test.jsonl", nv)
    if any(r["frozen"] is None for r in tr + te):
        raise ValueError("risk study requires eligible masks only")
    linked = clusters(tr + te)
    blocked = set(linked[len(tr) :])
    clean = [
        r
        for r, g in zip(tr, linked[: len(tr)])
        if g not in blocked and r["family"] == "Voluson"
    ]
    sample = representatives(clean, 1215)
    test = representatives(te, 1216)
    np.random.default_rng(1217).shuffle(sample)
    sel = sample[: len(sample) // 3]
    other = sample[len(sel) :]
    fit_scores = candidates(sel, nf)
    pick = select_quality(fit_scores, failures(sel), groups=groups(sel))
    winner = pick["score"]
    grid = np.unique(np.quantile(fit_scores[winner], [0.6, 0.5, 0.4, 0.3, 0.2, 0.1]))[
        ::-1
    ]
    control = np.unique(
        np.quantile(fit_scores["full"], [0.6, 0.5, 0.4, 0.3, 0.2, 0.1])
    )[::-1]
    out = {"selection": pick, "n_selection": len(sel), "train_frames": len(clean)}
    out["stability_100"] = stability(clean, nf)
    for mode, key, thresholds, cal in [
        ("fixed", "full", np.arange(88, 79, -1) / 100, sample),
        ("auto", winner, grid, other),
        ("matched_full", "full", control, other),
    ]:
        pipe = f"hc18-v1/{src}/{mode}/{key}/dice85"
        scores = candidates(cal, nf)[key]
        ts = candidates(te, nf)[key]
        gs = candidates(test, nf)[key]
        result = {"score": key, "test_auc": auc(ts, failures(te))}
        for target in (0.05, 0.10, 0.20):
            policy = calibrate_risk(
                scores,
                failures(cal),
                groups=groups(cal),
                thresholds=thresholds,
                target=target,
                pipeline=pipe,
            )
            result[str(target)] = {
                "policy": policy,
                "all": apply(te, ts, policy, pipe),
                "representatives": apply(test, gs, policy, pipe),
            }
        out[mode] = result
    return out


def hips(root, name):
    rows = load(root / f"{name}.jsonl", 55)
    folds = []
    for g in sorted(set(groups(rows))):
        tr = [r for r in rows if r["group"] != g]
        te = [r for r in rows if r["group"] == g]
        # Scores are frozen. Inner selection ranks all frames of the other three patients.
        y = failures(tr, 0.90)
        b = failures(te, 0.90)
        if not y.any() or y.all():
            folds.append(
                {"status": "insufficient_classes", "n": len(te), "bad": int(b.sum())}
            )
            continue
        from compare import cumulative

        losses = {
            k: float(cumulative(x, y[:, None])[:, 0].mean())
            for k, x in candidates(tr).items()
        }
        key = min(losses, key=lambda k: (losses[k], k))
        scores = candidates(te)[key]
        folds.append(
            {
                "status": "selected",
                "score": key,
                "n": len(te),
                "bad": int(b.sum()),
                "auc": auc(scores, b),
            }
        )
    return folds


def run(root):
    nf = json.loads((root / "head_local.json").read_text())["no_flip"]
    branch = {"full": nf, "thresholds": nf["thresholds"]}
    return {
        "FP": heads(root, "FP", 757, 880, branch),
        "UCL": heads(root, "UCL", 110, 49, branch),
        "hip_folds": {k: hips(root, k) for k in ["hip", "ultrasam", "medsam"]},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("cache", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out.write_text(json.dumps(run(args.cache), indent=2, allow_nan=False) + "\n")

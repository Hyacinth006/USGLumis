"""Compare quality scores on identical outputs. Only write cohort summaries."""

import argparse
import json
from pathlib import Path

import numpy as np
from analyze import HIP, auc, clusters, load, predict, rnd, train


def cumulative(scores, outcomes):
    """Expected means at every top-k budget under uniform tie breaking."""
    s = np.asarray(scores)
    x = np.asarray(outcomes, dtype=float)
    if (
        not len(s)
        or x.ndim != 2
        or s.shape != (len(x),)
        or not (np.isfinite(s).all() and np.isfinite(x).all())
    ):
        raise ValueError("expected aligned, nonempty and finite scores and outcomes")
    levels, idx, counts = np.unique(-s, return_inverse=True, return_counts=True)
    means = np.zeros((len(levels), x.shape[1]))
    np.add.at(means, idx, x)
    values = np.repeat(means / counts[:, None], counts, axis=0)
    return np.cumsum(values, axis=0) / np.arange(1, len(x) + 1)[:, None]


def paired_auc(scores, bad, groups, draws=2000):
    """One cluster sample per draw shared across methods. Lower scores flag failures."""
    unique, idx = np.unique(groups, return_inverse=True)
    rng = np.random.default_rng(1214)
    n = len(unique)
    weights = np.array(
        [np.bincount(rng.integers(n, size=n), minlength=n)[idx] for _ in range(draws)]
    )
    pos = weights @ bad.astype(int)
    den = pos * (weights.sum(axis=1) - pos)
    ok = den > 0
    weights = weights[ok]
    if not ok.any():
        raise ValueError("no two-class bootstrap samples")
    aucs = {}
    for name, values in scores.items():
        order = np.argsort(values)
        start = np.r_[0, np.flatnonzero(np.diff(values[order])) + 1]
        w = weights[:, order]
        fail = np.add.reduceat(w * bad[order], start, axis=1)
        good = np.add.reduceat(w * ~bad[order], start, axis=1)
        aucs[name] = ((fail.cumsum(axis=1) - 0.5 * fail) * good).sum(axis=1) / den[ok]

    def bounds(x):
        return [rnd(q) for q in np.quantile(x, [0.025, 0.975])]

    return {
        name: {
            "auc_ci": bounds(v),
            "delta_ci": bounds(aucs["gate"] - v),
            "draws": len(v),
        }
        for name, v in aucs.items()
    }


def operating_points(calibration, rows):
    """Choose score cutoffs on separate, same-family Train frames without Dice labels."""
    group_ids = {r["group"] for r in rows}
    pixels = {r["digest"] for r in rows}
    fit_scores = [
        r["frozen"]
        for r in calibration
        if r["family"] == "Voluson"
        and r["group"] not in group_ids
        and r["digest"] not in pixels
    ]
    points = {}
    for budget in [20, 40, 50, 60, 80, 90]:
        threshold = float(np.quantile(fit_scores, 1 - budget / 100))
        kept = [r for r in rows if r["frozen"] >= threshold]
        points[str(budget)] = {
            "threshold": threshold,
            "kept": len(kept),
            "failures": sum(r["dice"] < 0.85 for r in kept),
            "ape": rnd(np.mean([r["ape"] for r in kept])) if kept else None,
        }
    return {"train_n": len(fit_scores), "points": points}


def evaluate(rows, gate, line, extra=None):
    def col(k):
        return np.array([r[k] for r in rows], dtype=float)

    head = "ape" in rows[0]
    scores = {
        "gate": np.array(gate),
        "compactness": col("compactness"),
        "entropy": -col("fg_entropy"),
        "mean_prob": col("fg_mean_prob"),
        "max_prob": col("max_prob"),
        "lcc_ratio": col("lcc_ratio"),
        "ambiguity": -col("amb_ratio"),
        "sharpness": col("sharp_ratio"),
    }
    if extra:
        scores.update(extra)
    if rows[0].get("sam_score") is not None:
        scores["native"] = col("sam_score")
    d = col("dice")
    bad = d < line
    if not bad.any() or bad.all():
        raise ValueError("need both classes")
    y = np.column_stack([bad, d] + ([col("ape")] if head else []))
    metrics = ["risk", "dice"] + (["ape"] if head else [])
    ci = paired_auc(scores, bad, clusters(rows)) if head else {}
    out = {}
    for name, s in scores.items():
        curve = cumulative(s, y)
        points = {}
        for pct in range(5, 101, 5):
            k = max(1, (len(rows) * pct + 50) // 100)
            points[str(pct)] = dict(
                kept=k,
                expected_failures=rnd(curve[k - 1, 0] * k),
                **dict(zip(metrics, map(rnd, curve[k - 1]))),
            )
        out[name] = dict(
            auc=auc(s, bad),
            delta=rnd(auc(scores["gate"], bad) - auc(s, bad)),
            aurc=rnd(curve[:, 0].mean()),
            distinct=len(np.unique(s)),
            points=points,
            **ci.get(name, {}),
        )
    return {"n": len(rows), "failures": int(bad.sum()), "cutoff": line, "methods": out}


def compare(cache):
    cal = json.loads((cache / "head_local.json").read_text())
    nf = cal["no_flip"]
    no_flip = {"full": nf, "thresholds": nf["thresholds"]}
    report = {}
    for name, nt, nv in [("FP", 757, 880), ("UCL", 110, 49)]:
        rows = load(cache / f"{name}_Test.jsonl", nv)
        tr = load(cache / f"{name}_Train.jsonl", nt)
        for r in rows + tr:
            if r["frozen"] is None or abs(predict(r, cal)[0] - r["frozen"]) > 1e-9:
                raise ValueError("expected a scored mask from the frozen model")
        extra = {
            "no_flip": np.array([predict(r, no_flip)[0] for r in rows]),
            "flip": np.array([r["flip_dice"] for r in rows]),
        }
        report[name] = evaluate(rows, [r["frozen"] for r in rows], 0.85, extra)
        report[name]["train_thresholds"] = operating_points(tr, rows)
    for name in ["hip", "ultrasam", "medsam"]:
        rows = load(cache / f"{name}.jsonl", 55)
        groups = {r["group"] for r in rows}
        fits = {
            g: train([r for r in rows if r["group"] != g], HIP, name) for g in groups
        }
        gate = [predict(r, fits[r["group"]])[0] for r in rows]
        report[name] = evaluate(rows, gate, 0.90)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("cache", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out.write_text(
        json.dumps(compare(args.cache), allow_nan=False, indent=2) + "\n"
    )

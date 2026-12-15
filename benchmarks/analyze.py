"""Grouped validation and aggregate-only reporting. Keep per-image caches local."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.stats import rankdata, spearmanr

from usglumis import fit

HIP = ["fg_entropy", "compactness"]
HEAD = HIP + ["flip_dice", "lcc_ratio"]


def load(path, count):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    if len(rows) != count or len({r["id"] for r in rows}) != count:
        raise ValueError(f"incomplete or duplicated rows in {path}")
    return rows


def rnd(v):
    return round(float(v), 5) if np.isfinite(v) else None


def avg(v):
    return rnd(np.mean(v)) if len(v) else None


def rho(x, y):
    if len(x) < 2 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return None
    return rnd(spearmanr(x, y).statistic)


def auc(score, bad):
    n = int(bad.sum())
    if n in (0, len(bad)):
        return None
    return rnd((rankdata(-score)[bad].sum() - n * (n + 1) / 2) / (n * (len(bad) - n)))


def predict(row, cal):
    # Offline replay on cached features. Online code must call assess on the mask.
    if row.get("frozen", 1) is None:
        return None, "reject"
    m = cal["full"]
    z = (np.array([row[k] for k in m["features"]]) - m["mean"]) / m["std"]
    score = float(np.clip(z @ m["coef"] + m["intercept"], 0, 1))
    t = cal["thresholds"]
    return score, (
        "reject"
        if score < t["reject_at"]
        else "accept"
        if score >= t["pass_at"]
        else "review"
    )


def train(data, features, pipe):
    data = [r for r in data if r.get("frozen", 1) is not None]
    return fit(
        data,
        [r["dice"] for r in data],
        groups=[r["group"] for r in data],
        features=features,
        pipeline=pipe,
    )


def clusters(rows):
    # Exact pixel copies must remain together even if linked to different IDs.
    parent = {r["group"]: r["group"] for r in rows}

    def find(g):
        while g != parent[g]:
            parent[g] = parent[parent[g]]
            g = parent[g]
        return g

    seen = {}
    for row in rows:
        g = row["group"]
        other = seen.setdefault(row["digest"], g)
        parent[find(g)] = find(other)
    return [find(r["group"]) for r in rows]


def boot_auc(scores, bad, groups):
    """Resample subject clusters, giving tied scores half credit."""
    if len(set(groups)) < 10:
        return None
    rng = np.random.default_rng(1214)
    unique, idx = np.unique(groups, return_inverse=True)
    n = len(unique)
    levels, inverse = np.unique(scores, return_inverse=True)
    vals = []
    for _ in range(2000):
        weights = np.bincount(rng.integers(n, size=n), minlength=n)[idx]
        pos = np.bincount(inverse, weights=weights * bad, minlength=len(levels))
        neg = np.bincount(inverse, weights=weights * (~bad), minlength=len(levels))
        if pos.sum() and neg.sum():
            vals.append((neg @ (pos.cumsum() - 0.5 * pos)) / (pos.sum() * neg.sum()))
    return [rnd(v) for v in np.quantile(vals, [0.025, 0.975])] if vals else None


def boot_delta(values, keep, groups):
    """Paired percentile CI for retained minus all, resampling whole groups."""
    _, idx = np.unique(groups, return_inverse=True)
    n = len(set(groups))
    if n < 10 or not keep.any():
        return None
    rng = np.random.default_rng(1214)
    draws = rng.integers(0, n, (2000, n))

    def sums(w):
        return np.bincount(idx, weights=w, minlength=n)[draws].sum(1)

    num = sums(values * keep)
    den = sums(keep)
    ok = den > 0
    allmean = sums(values) / sums(np.ones(len(idx)))
    delta = num[ok] / den[ok] - allmean[ok]
    return [rnd(x) for x in np.quantile(delta, [0.025, 0.975])]


def summary(rows, scores, decisions, line, bootstrap=False):
    valid = np.array([s is not None for s in scores])
    if np.any(~valid & (np.asarray(decisions) != "reject")):
        raise ValueError("unscored observations must be rejected")
    scores = np.asarray(scores, dtype=float)[valid]
    if not np.isfinite(scores).all():
        raise ValueError("invalid score")
    d = np.array([r["dice"] for r in rows])
    bad = d < line
    g = [r["group"] for r in rows]
    result = {
        "n": len(rows),
        "groups": len(set(g)),
        "bad": int(bad.sum()),
        "hard_rejects": int((~valid).sum()),
        "rho": rho(scores, d[valid]),
        "score_mae": avg(abs(scores - d[valid])),
        "failure_auc": auc(scores, bad[valid]),
    }
    result["tiers"] = {}
    for state in ("reject", "review", "accept"):
        part = np.asarray(decisions) == state
        result["tiers"][state] = {
            "n": int(part.sum()),
            "below": int((part & bad).sum()),
            "mean_dice": avg(d[part]),
        }
    if bootstrap:
        g = clusters(rows)
        result["clusters"] = len(set(g))
        result["failure_auc_ci"] = boot_auc(scores, bad[valid], np.asarray(g)[valid])
    if "sam_score" in rows[0] and rows[0]["sam_score"] is not None:
        native = np.array([r["sam_score"] for r in rows])
        result.update(sam_rho=rho(native, d), sam_failure_auc=auc(native, bad))
    for policy, block in [("off", ()), ("A", ("reject",)), ("B", ("reject", "review"))]:
        keep = ~np.isin(decisions, block)
        v = {
            "kept": int(keep.sum()),
            "blocked_bad": int((bad & ~keep).sum()),
            "blocked_good": int((~bad & ~keep).sum()),
            "kept_bad": int((bad & keep).sum()),
            "mean_dice": avg(d[keep]),
            "median_dice": rnd(np.median(d[keep])) if keep.any() else None,
        }
        if "ape" in rows[0]:
            ape = np.array([r["ape"] for r in rows])
            mm = [
                r["error_mm"]
                for r, k in zip(rows, keep)
                if k and r["error_mm"] is not None
            ]
            v.update(
                mean_ape_pct=avg(ape[keep]),
                median_ape_pct=rnd(np.median(ape[keep])) if keep.any() else None,
                mm_n=len(mm),
                mae_mm=avg(mm),
            )
            if bootstrap and policy != "off":
                v.update(
                    delta_ape_ci=boot_delta(ape, keep, g),
                    delta_dice_ci=boot_delta(d, keep, g),
                )
        result[policy] = v
    return result


def evaluate(rows, cal=None, bootstrap=False):
    if cal is None:
        pairs = [(r["frozen"], r["decision"]) for r in rows]
    else:
        pairs = [predict(r, cal) for r in rows]
    return summary(rows, *zip(*pairs), 0.85, bootstrap=bootstrap)


def head(root):
    out = {}
    hc = set((root / "hc18_hashes.txt").read_text().splitlines())
    if len(hc) < 900:
        raise ValueError("incomplete HC18 hash list")
    hc_fit = set((root / "hc18_fit_hashes.txt").read_text().splitlines())
    assert len(hc_fit) > 900
    seen = set()
    for ds, nt, nv in [("FP", 757, 880), ("UCL", 110, 49)]:
        tr = load(root / f"{ds}_Train.jsonl", nt)
        te = load(root / f"{ds}_Test.jsonl", nv)
        tg = {r["group"] for r in te}
        th = {r["digest"] for r in te}
        calibration = [r for r in tr if r["group"] not in tg and r["digest"] not in th]
        hashes = {r["digest"] for r in tr + te}
        if hashes & (hc | hc_fit | seen):
            raise ValueError("cross-source pixel duplicate")
        seen.update(hashes)
        cal = train(calibration, HEAD, ds)
        counts = Counter(r["digest"] for r in te)
        unique = list({r["digest"]: r for r in reversed(te)}.values())
        once = [r for r in te if counts[r["digest"]] == 1]
        original = json.loads((root / "head_local.json").read_text())
        for item in te + tr:
            score, decision = predict(item, original)
            assert decision == item["decision"] and (
                score is None
                if item["frozen"] is None
                else abs(score - item["frozen"]) < 1e-9
            )
        row = {
            "frozen_unique": evaluate(unique),
            "frozen_nonrepeated": evaluate(once),
            "frozen": evaluate(te, bootstrap=True),
            "recalibrated": evaluate(te, cal, bootstrap=True),
            "train_n": nt,
            "calibration_n": cal["n_samples"],
            "calibration_groups": cal["n_groups"],
            "calibration_thresholds": cal["thresholds"],
            "excluded_groups": len({r["group"] for r in tr} & tg),
            "shared_pixel_hashes": len({r["digest"] for r in tr} & th),
            "test_distinct_pixel_hashes": len(th),
            "test_outside": sum(r["outside"] for r in te),
            "frozen_inbounds": evaluate([r for r in te if not r["outside"]]),
            "hard_rejects": sum(r["frozen"] is None for r in te),
        }
        normal = [r for r in calibration if r["ref_px"] >= 100]
        row["tiny_train_references"] = len(calibration) - len(normal)
        if len(normal) != len(calibration):
            row["recalibrated_without_tiny"] = evaluate(te, train(normal, HEAD, ds))
        if ds == "FP":
            assert all(r["family"] == "Voluson" for r in te)
            vol = [r for r in calibration if r["family"] == "Voluson"]
            vc = train(vol, HEAD, "FP_voluson")
            row["voluson_calibration_n"] = vc["n_samples"]
            row["voluson_calibration_groups"] = vc["n_groups"]
            row["voluson_calibration_thresholds"] = vc["thresholds"]
            row["recalibrated_voluson_only"] = evaluate(te, vc, bootstrap=True)
            row["train_only_frozen_by_family"] = {
                family: evaluate([r for r in tr if r["family"] == family])
                for family in ["Aloka", "Voluson"]
            }
        out[ds] = row
    out["hc18_unique_hashes"] = len(hc)
    out["fit_unique_hashes"] = len(hc_fit)
    out["cross_source_duplicate_count"] = 0
    return out


def hip(root):
    by_model = {m: load(root / f"{m}.jsonl", 55) for m in ["hip", "ultrasam", "medsam"]}
    groups = sorted({r["group"] for r in by_model["hip"]})
    assert len(groups) == 4
    for rows in by_model.values():
        assert [r["id"] for r in rows] == [r["id"] for r in by_model["hip"]]
    results = {}
    fits = {}
    for model, rows in by_model.items():
        fits[model] = {
            g: train([r for r in rows if r["group"] != g], HIP, model) for g in groups
        }
    for model, rows in by_model.items():
        scores = [predict(r, fits[model][r["group"]]) for r in rows]
        result = summary(rows, *zip(*scores), 0.90)
        result["folds"] = []
        for i, g in enumerate(groups):
            subset = [r for r in rows if r["group"] == g]
            part = summary(
                subset, *zip(*(predict(r, fits[model][g]) for r in subset)), 0.90
            )
            part["thresholds"] = fits[model][g]["thresholds"]
            result["folds"].append(part)
        if model != "hip":
            for key, data in [
                ("upstream_only", by_model["hip"]),
                ("transferred", rows),
            ]:
                paired = [predict(r, fits["hip"][r["group"]]) for r in data]
                result[key] = summary(rows, *zip(*paired), 0.90)
            result["upstream_good_final_bad"] = sum(
                a["dice"] >= 0.9 > b["dice"] for a, b in zip(by_model["hip"], rows)
            )
            result["upstream_bad_final_good"] = sum(
                a["dice"] < 0.9 <= b["dice"] for a, b in zip(by_model["hip"], rows)
            )
        results[model] = result
    return results


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cache", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--which", choices=["head", "hip", "both"], default="both")
    args = ap.parse_args()
    report = {
        name: fn(args.cache)
        for name, fn in [("head", head), ("hip", hip)]
        if args.which in [name, "both"]
    }
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")

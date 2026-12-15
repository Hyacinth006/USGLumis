"""Optional selective prediction on a frozen, higher-is-better quality score."""

from functools import lru_cache

import numpy as np
from scipy.stats import beta

from .core import _number, _valid_group


def _sample(scores, bad, groups):
    x = np.asarray(scores)
    y = np.asarray(bad)
    ids = list(groups)
    if (
        x.ndim != 1
        or not len(x)
        or x.dtype.kind not in "fiu"
        or not np.isfinite(x).all()
    ):
        raise ValueError("expected finite real scores")
    if y.shape != x.shape or y.dtype.kind != "b":
        raise ValueError("supply one boolean failure flag per score")
    if (
        len(ids) != len(x)
        or any(not _valid_group(g) for g in ids)
        or len(set(map(str, ids))) != len(x)
    ):
        raise ValueError("supply one independent observation per group")
    return x.astype(float), y


def select_quality(candidates, bad, *, groups):
    """Choose a frozen score by lowest mean selective risk, breaking ties by name."""
    groups = list(groups)
    losses = {}
    if not candidates:
        raise ValueError("no candidate scores")
    for name, scores in candidates.items():
        if not isinstance(name, str) or not name.strip():
            raise ValueError("name every candidate")
        x, y = _sample(scores, bad, groups)
        if not y.any() or y.all():
            raise ValueError("selection needs both outcome classes")
        _, idx, n = np.unique(-x, return_inverse=True, return_counts=True)
        means = np.bincount(idx.ravel(), weights=y) / n
        losses[name] = float(
            np.mean(np.cumsum(np.repeat(means, n)) / np.arange(1, len(y) + 1))
        )
    return {"score": min(losses, key=lambda k: (losses[k], k)), "aurc": losses}


def _unit(v):
    return _number(v) and 0 < float(v) < 1


@lru_cache(maxsize=256)
def _upper(k, n, confidence):
    if type(k) is not int or type(n) is not int or not 0 <= k <= n:
        raise ValueError("invalid failure count")
    upper = 1.0 if k == n else float(beta.ppf(confidence, k + 1, n - k))
    if not np.isfinite(upper):
        raise ValueError("undefined binomial bound")
    return upper


def calibrate_risk(
    scores, bad, *, groups, thresholds, target, pipeline, confidence=0.95
):
    """Fixed sequence of exact binomial tests. Freeze the grid before calibration."""
    x, y = _sample(scores, bad, groups)
    if (
        not _unit(target)
        or not _unit(confidence)
        or not isinstance(pipeline, str)
        or not pipeline.strip()
    ):
        raise ValueError("invalid target, confidence or score pipeline")
    target, confidence = float(target), float(confidence)
    grid = np.asarray(thresholds)
    if (
        grid.ndim != 1
        or not len(grid)
        or grid.dtype.kind not in "fiu"
        or not np.isfinite(grid).all()
        or np.any(grid[1:] >= grid[:-1])
    ):
        raise ValueError("expected strictly decreasing finite cutoffs")
    checks = []
    chosen = None
    for cutoff in grid:
        kept = x >= cutoff
        n = int(kept.sum())
        k = int(y[kept].sum())
        upper = _upper(k, n, confidence)
        checks.append(
            {"threshold": float(cutoff), "kept": n, "failures": k, "upper": upper}
        )
        if upper > target:
            break
        chosen = float(cutoff)
    return {
        "pipeline": pipeline,
        "target": target,
        "confidence": confidence,
        "threshold": chosen,
        "status": "review_all" if chosen is None else "supported",
        "checks": checks,
        "groups": len(x),
        "grid": grid.astype(float).tolist(),
    }


def _validate_policy(policy, pipeline):
    """Validate all branches, including review-only and missing-score paths."""
    required = {
        "pipeline",
        "target",
        "confidence",
        "threshold",
        "status",
        "checks",
        "groups",
        "grid",
    }
    if not isinstance(policy, dict) or not required.issubset(policy):
        raise ValueError("missing or malformed risk policy")
    if (
        not isinstance(pipeline, str)
        or not pipeline.strip()
        or not isinstance(policy["pipeline"], str)
        or policy["pipeline"] != pipeline
    ):
        raise ValueError("score pipeline mismatch")
    target, confidence = policy["target"], policy["confidence"]
    if not _unit(target) or not _unit(confidence):
        raise ValueError("invalid risk settings")
    groups, checks, grid = policy["groups"], policy["checks"], policy["grid"]
    if (
        type(groups) is not int
        or groups < 1
        or not isinstance(checks, list)
        or not checks
    ):
        raise ValueError("invalid groups or checks")
    if (
        not isinstance(grid, list)
        or len(grid) < len(checks)
        or not all(map(_number, grid))
        or any(grid[j - 1] <= grid[j] for j in range(1, len(grid)))
    ):
        raise ValueError("invalid threshold grid")
    last = None
    prev_n = prev_k = 0
    for i, step in enumerate(checks):
        if not isinstance(step, dict) or not {
            "threshold",
            "kept",
            "failures",
            "upper",
        }.issubset(step):
            raise ValueError("missing calibration step")
        n, k = step["kept"], step["failures"]
        if not _number(step["threshold"]) or step["threshold"] != grid[i]:
            raise ValueError("check does not match threshold grid")
        if (
            type(n) is not int
            or type(k) is not int
            or not prev_n <= n <= groups
            or not 0 <= k - prev_k <= n - prev_n
        ):
            raise ValueError("inconsistent nested counts")
        bound = _upper(k, n, float(confidence))
        if not _number(step["upper"]) or abs(bound - float(step["upper"])) > 1e-12:
            raise ValueError("inconsistent calibration bound")
        if bound > target:
            if i != len(checks) - 1:
                raise ValueError("checks after first failed bound")
            break
        last = grid[i]
        prev_n, prev_k = n, k
    else:
        if len(grid) != len(checks):
            raise ValueError("incomplete calibration sequence")
    t = policy["threshold"]
    expected = "review_all" if last is None else "supported"
    if (
        not isinstance(policy["status"], str)
        or policy["status"] != expected
        or (t is not None and not _number(t))
        or t != last
    ):
        raise ValueError("decision does not match calibration")
    return t


def risk_decision(score, *, policy, pipeline):
    """A second screen for valid masks only. Preserve any upstream rejection."""
    t = _validate_policy(policy, pipeline)
    if score is None:
        return "review"
    if not _number(score):
        raise ValueError("invalid score")
    return "accept" if t is not None and score >= t else "review"

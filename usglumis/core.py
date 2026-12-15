"""Mask quality features and grouped ridge regression."""

from __future__ import annotations

import hashlib

import numpy as np
from scipy import ndimage as ndi

FEATURES = [
    "area",
    "fg_mean_prob",
    "amb_ratio",
    "fg_entropy",
    "sharp_ratio",
    "lcc_ratio",
    "hole_ratio",
    "compactness",
    "border_touch",
    "flip_dice",
]


def largest_component(mask: np.ndarray) -> np.ndarray:
    m = mask.astype(bool)
    lab, n = ndi.label(m)
    if n == 0:
        return m
    sizes = ndi.sum(m, lab, range(1, n + 1))
    return lab == (int(np.argmax(sizes)) + 1)


def _resize(prob: np.ndarray, shape) -> np.ndarray:
    if prob.shape == tuple(shape):
        return prob.astype(np.float64)
    zoom = (shape[0] / prob.shape[0], shape[1] / prob.shape[1])
    return ndi.zoom(prob.astype(np.float64), zoom, order=1)


def _dice(a: np.ndarray, b: np.ndarray) -> float:
    s = int(a.sum()) + int(b.sum())
    return float(2.0 * (a & b).sum() / s) if s else 0.0


def _perimeter(filled: np.ndarray) -> float:
    """Mid-point contour length of a binary mask, summed over 2x2 cells.

    Counting boundary pixels under-measures diagonal edges and used to let
    4*pi*A/P^2 exceed 1; this marching-squares variant does not depend on
    cv2/skimage and stays close to the Euclidean perimeter.
    """
    p = np.pad(filled.astype(np.uint8), 1)
    a, b = p[:-1, :-1], p[:-1, 1:]
    c, d = p[1:, :-1], p[1:, 1:]
    s = a + b + c + d
    one = int(((s == 1) | (s == 3)).sum())
    adj = int((((a & b) | (b & d) | (d & c) | (c & a)) & (s == 2)).sum())
    diag = int((((a & d) | (b & c)) & (s == 2)).sum())
    return one * np.sqrt(0.5) + adj + diag * np.sqrt(2.0)


def _extract(prob, mask=None, perturbed=None) -> dict:
    """All features are ratios; no absolute pixel size is used anywhere.

    Probability-map features (entropy, mean probability, ambiguity, sharpness,
    connected components) are read at the map's native resolution; geometry
    (area, compactness, holes, border contact) uses the final binary mask, as
    the exported mask is what a downstream reader would see.
    """
    prob = np.asarray(prob, dtype=np.float64)
    if prob.ndim != 2:
        raise ValueError("prob must be a 2-D array")
    if not np.all(np.isfinite(prob)):
        raise ValueError("prob contains NaN or Inf")
    p = np.clip(prob, 0.0, 1.0)
    if mask is None:
        mask = largest_component(p > 0.5)
    mask = np.asarray(mask).astype(bool)

    fg = p > 0.1
    fg_n = int(fg.sum())
    ent = -(p * np.log(p + 1e-8) + (1 - p) * np.log(1 - p + 1e-8)) / np.log(2.0)
    raw = p > 0.5
    boundary = raw & ~ndi.binary_erosion(raw)
    gy, gx = np.gradient(p)
    gm = np.hypot(gx, gy)
    sharp = float(gm[boundary].mean() / (gm.mean() + 1e-9)) if boundary.any() else 0.0
    lcc = largest_component(raw)
    filled = ndi.binary_fill_holes(mask)
    perim = _perimeter(filled)
    comp = min(1.0, float(4 * np.pi * filled.sum() / (perim**2))) if perim > 0 else 0.0
    border = np.zeros_like(mask)
    border[0, :] = border[-1, :] = border[:, 0] = border[:, -1] = True

    out = {
        "area": float(mask.mean()),
        "fg_mean_prob": float(p[fg].mean()) if fg_n else 0.0,
        "amb_ratio": float((fg & (p > 0.2) & (p < 0.8)).sum() / fg_n) if fg_n else 0.0,
        "fg_entropy": float(ent[fg].mean()) if fg_n else 0.0,
        "sharp_ratio": sharp,
        "lcc_ratio": float(lcc.sum() / raw.sum()) if raw.sum() else 0.0,
        "hole_ratio": float((filled.sum() - mask.sum()) / max(filled.sum(), 1)),
        "compactness": comp,
        "border_touch": float((mask & border).sum() / max(mask.sum(), 1)),
    }
    if perturbed is not None:
        pert = np.asarray(perturbed, dtype=np.float64)
        if not np.all(np.isfinite(pert)):
            raise ValueError("perturbed contains NaN or Inf")
        p2 = _resize(np.clip(pert, 0.0, 1.0), mask.shape)
        out["flip_dice"] = _dice(mask, largest_component(p2 > 0.5))
    else:
        out["flip_dice"] = None
    return {k: (None if v is None else round(float(v), 5)) for k, v in out.items()}


def _zscore(X, mu, sd):
    X = np.asarray(X, dtype=np.float64)
    sd = np.where(
        np.asarray(sd, dtype=np.float64) < 1e-9, 1.0, np.asarray(sd, dtype=np.float64)
    )
    return (X - np.asarray(mu, dtype=np.float64)) / sd


def _ridge_fit(Z, y, lam):
    A = np.einsum("ni,nj->ij", Z, Z) + lam * np.eye(Z.shape[1])
    coef = np.linalg.solve(A, np.einsum("ni,n->i", Z, y - y.mean()))
    return coef, float(y.mean())


def _cv_spearman(X, y, lam, folds):
    from scipy.stats import spearmanr

    pred = np.zeros(len(y))
    for tr, te in folds:
        mu, sd = X[tr].mean(0), X[tr].std(0)
        coef, b = _ridge_fit(_zscore(X[tr], mu, sd), y[tr], lam)
        pred[te] = (_zscore(X[te], mu, sd) * coef).sum(1) + b
    pred = np.clip(pred, 0.0, 1.0)  # same range as predict()/_linear()
    return float(spearmanr(pred, y).statistic), pred


def _make_folds(n, groups, k=5):
    """Deterministic k-fold: whole groups stay together, folds balanced by size.

    Groups are assigned largest-first to the lightest fold, which keeps folds close
    in size without shuffling. With groups=None, rows are dealt round-robin.
    """
    if groups is None:
        k = min(k, n)
        assign = np.arange(n) % k
    else:
        g = np.asarray(groups)
        uniq = sorted(set(g.tolist()), key=lambda v: (-int((g == v).sum()), str(v)))
        k = min(k, len(uniq))
        assign = np.empty(n, dtype=int)
        load = [0] * k
        for gv in uniq:
            f = int(np.argmin(load))
            sel = g == gv
            assign[sel] = f
            load[f] += int(sel.sum())
    idx = np.arange(n)
    return [(idx[assign != f], idx[assign == f]) for f in range(k)]


def _fit_branch(x, y, names, folds):
    best = None
    for lam in (0.1, 1.0, 10.0, 100.0, 300.0):
        rho, pred = _cv_spearman(x, y, lam, folds)
        if np.isfinite(rho) and (best is None or rho > best[0]):
            best = (rho, lam, pred)
    if best is None:
        raise ValueError("no finite grouped rank correlation")
    rho, lam, pred = best
    mu, sd = x.mean(0), x.std(0)
    coef, intercept = _ridge_fit(_zscore(x, mu, sd), y, lam)
    model = {
        "features": names,
        "mean": mu.tolist(),
        "std": sd.tolist(),
        "coef": coef.tolist(),
        "intercept": intercept,
    }
    thresholds = {
        "reject_at": round(float(np.quantile(pred, 0.10)), 3),
        "pass_at": round(float(np.quantile(pred, 0.50)), 3),
        "rule": "p10 and p50 of grouped out-of-fold scores",
    }
    return model, {"ridge": lam, "cv_spearman": round(rho, 4), "thresholds": thresholds}


def _array(a, name):
    v = np.asarray(a)
    if (
        v.ndim != 2
        or min(v.shape) < 2
        or v.dtype.kind not in "biuf"
        or not np.isfinite(v).all()
    ):
        raise ValueError(f"{name} must be a finite real 2-D array of at least 2x2")
    return v


def _prob(a):
    v = _array(a, "probability")
    if v.dtype.kind != "f":
        raise ValueError("expected a floating-point probability map in [0, 1]")
    if v.min() < 0 or v.max() > 1:
        raise ValueError("expected probabilities in [0, 1], not logits")
    return v


def default_mask(prob):
    """Return the same four-connected component used by assess without a mask."""
    return largest_component(_prob(prob) > 0.5)


def _inputs(prob, mask, perturbed):
    p = _prob(prob)
    if mask is None:
        m = largest_component(p > 0.5)
    else:
        m = _array(mask, "mask")
        if not (((m == 0) | (m == 1)).all() or ((m == 0) | (m == 255)).all()):
            raise ValueError("mask must be binary (0/1 or 0/255)")
        m = m.astype(bool)
    if perturbed is not None:
        perturbed = _prob(perturbed)
        if perturbed.shape != p.shape:
            raise ValueError("align perturbation to the native probability grid")
    return p, m, perturbed


class DegenerateMaskError(ValueError):
    """A structurally rejected prediction has no regression features."""


def _rejection(p, m):
    raw = p > 0.5
    if not m.any() or m.all() or not raw.any() or raw.all():
        return "empty_or_full"
    if (
        m.sum() < 4
        or not ndi.binary_erosion(m).any()
        or not ndi.binary_erosion(raw).any()
    ):
        return "no_interior"
    if not np.any(m & (_resize(p, m.shape) > 0.5)):
        raise ValueError("mask and probability foregrounds do not overlap")
    return None


def extract(prob, mask=None, perturbed=None):
    """Extract eligible features. Count DegenerateMaskError separately from fit rows."""
    p, m, pert = _inputs(prob, mask, perturbed)
    reason = _rejection(p, m)
    if reason:
        raise DegenerateMaskError(reason)
    return _extract(p, m, pert)


def _number(value):
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        return False
    try:
        return bool(np.isfinite(float(value)))
    except OverflowError:
        return False


def _valid_group(g):
    return (
        not isinstance(g, (bool, np.bool_))
        and isinstance(g, (str, int, np.integer))
        and bool(str(g).strip())
    )


def _thresholds(thr):
    if not isinstance(thr, dict):
        raise ValueError("missing thresholds")  # noqa: TRY004
    a, b = thr.get("reject_at"), thr.get("pass_at")
    if not all(_number(t) for t in (a, b)) or not 0 <= a < b <= 1:
        raise ValueError("expected 0 <= reject_at < pass_at <= 1")
    return float(a), float(b)


def _validate_model(model):
    if not isinstance(model, dict):
        raise ValueError("missing regression model")  # noqa: TRY004
    names = model.get("features")
    if (
        not isinstance(names, list)
        or not names
        or any(f not in FEATURES for f in names)
        or len(set(names)) != len(names)
    ):
        raise ValueError("invalid feature list")
    for key in ("mean", "std", "coef"):
        v = np.asarray(model.get(key))
        if (
            v.shape != (len(names),)
            or v.dtype.kind not in "fiu"
            or not np.isfinite(v).all()
        ):
            raise ValueError(f"invalid model {key}")
        if key == "std" and (v <= 0).any():
            raise ValueError("all standard deviations must be positive")
    if not _number(model.get("intercept")):
        raise ValueError("invalid intercept")


def validate(calibrator, pipeline):
    """Check schema, preprocessing identity and both possible scoring branches."""
    if not isinstance(pipeline, str) or not pipeline.strip():
        raise ValueError("a non-empty pipeline ID is required")
    if (
        not isinstance(calibrator, dict)
        or type(calibrator.get("schema")) is not int
        or calibrator.get("schema") != 1
        or calibrator.get("pipeline") != pipeline
    ):
        raise ValueError("calibrator schema or pipeline mismatch")
    _validate_model(calibrator.get("full"))
    _thresholds(calibrator.get("thresholds"))
    alt = calibrator.get("no_flip")
    if alt is not None:
        _validate_model(alt)
        _thresholds(alt.get("thresholds"))
        if "flip_dice" in alt["features"]:
            raise ValueError("no_flip cannot depend on flip_dice")


def assess(prob, mask=None, perturbed=None, *, calibrator, pipeline):
    """Score a specific binary mask. Invalid input raises; degenerate masks are rejected."""
    validate(calibrator, pipeline)
    p, m, pert = _inputs(prob, mask, perturbed)
    model = calibrator["full"]
    thr = calibrator["thresholds"]
    branch = "full"
    if "flip_dice" in model["features"] and pert is None:
        model = calibrator.get("no_flip")
        if model is None:
            raise ValueError("perturbation required by this calibrator")
        thr = model["thresholds"]
        branch = "no_flip"
    low, high = _thresholds(thr)
    digest = hashlib.sha256(
        np.asarray(m.shape, dtype="<i8").tobytes() + np.packbits(m).tobytes()
    ).hexdigest()
    result = {
        "pipeline": pipeline,
        "mask_sha256": digest,
        "branch": branch,
        "thresholds": {"reject_at": low, "pass_at": high},
        "decision": "reject",
        "estimated_dice": None,
        "features": {},
    }
    reason = _rejection(p, m)
    if reason:
        return {**result, "reason": reason}
    feats = _extract(p, m, pert)
    x = np.array([feats[k] for k in model["features"]])
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        raw = float(
            np.sum(((x - model["mean"]) / model["std"]) * model["coef"])
            + model["intercept"]
        )
    if not np.isfinite(raw):
        raise ValueError("non-finite score")
    score = float(np.clip(raw, 0, 1))
    decision = "accept" if score >= high else "reject" if score < low else "review"
    return {
        **result,
        "decision": decision,
        "estimated_dice": score,
        "features": feats,
        "reason": "calibrated",
    }


def fit(rows, dice, *, groups, pipeline, features):
    """Fit only eligible extract() rows and aligned labels and groups. Exclude hard rejects."""
    rows = list(rows)
    names = list(features)
    if (
        not names
        or any(f not in FEATURES for f in names)
        or len(set(names)) != len(names)
    ):
        raise ValueError("choose distinct known features")
    try:
        groups = list(groups)
    except TypeError as exc:
        raise ValueError("provide a group per row") from exc
    if len(groups) != len(rows) or np.asarray(groups).ndim != 1:
        raise ValueError("provide a group per row")
    if any(not _valid_group(g) for g in groups):
        raise ValueError("invalid group")
    groups = [str(g) for g in groups]
    if len(set(groups)) < 3:
        raise ValueError("at least three distinct groups required")
    # Validate before NumPy can promote mixed booleans and floats to a single dtype.
    try:
        labels = list(dice)
    except TypeError as exc:
        raise ValueError("provide numeric Dice values") from exc
    if not all(_number(v) for v in labels):
        raise ValueError("provide finite numeric Dice values, excluding booleans")
    y = np.asarray(labels, dtype=float)
    if (
        y.shape != (len(rows),)
        or not np.isfinite(y).all()
        or y.min() < 0
        or y.max() > 1
        or np.ptp(y) == 0
    ):
        raise ValueError("provide varied finite Dice values in [0,1] for all rows")
    try:
        values = [[r[k] for k in names] for r in rows]
        # CSV feature cells are numeric strings. Python callers supply scalars.
        if any(not (isinstance(v, str) or _number(v)) for row in values for v in row):
            raise ValueError("expected numeric scalar features")
        x = np.asarray(values, dtype=float)
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("missing or malformed feature") from exc
    if not np.isfinite(x).all() or (x.std(axis=0) < 1e-9).any():
        raise ValueError("non-finite or constant feature")
    folds = _make_folds(len(y), groups)
    full, stats = _fit_branch(x, y, names, folds)
    model = {
        "full": full,
        "no_flip": None,
        **stats,
        "observed_dice": [float(y.min()), float(y.max())],
    }
    if "flip_dice" in names and len(names) > 1:
        cols = [i for i, k in enumerate(names) if k != "flip_dice"]
        sub, stats = _fit_branch(x[:, cols], y, [names[i] for i in cols], folds)
        model["no_flip"] = {**sub, **stats}
    model.update(
        schema=1, pipeline=pipeline, n_groups=len(set(groups)), n_samples=len(rows)
    )
    validate(model, pipeline)
    return model

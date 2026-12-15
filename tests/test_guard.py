import json

import numpy as np
import pytest

from usglumis import assess, extract, fit

PIPE = "demo/v1"
y, x = np.mgrid[:64, :64]
p = np.where((x - 32) ** 2 + (y - 32) ** 2 < 200, 0.96, 0.01)


def cal():
    return {
        "schema": 1,
        "pipeline": PIPE,
        "full": {
            "features": ["compactness"],
            "mean": [0.5],
            "std": [1],
            "coef": [0],
            "intercept": 0.95,
        },
        "thresholds": {"reject_at": 0.5, "pass_at": 0.9},
    }


def check(prob=p, model=None, **kw):
    return assess(prob, calibrator=model or cal(), pipeline=PIPE, **kw)


@pytest.mark.parametrize(
    "a", [np.ones((32, 32)), np.zeros((32, 32)), np.eye(32), np.full((32, 32), 0.7)]
)
def test_degenerate(a):
    r = check(a)
    assert r["decision"] == "reject" and r["estimated_dice"] is None and r["reason"]


@pytest.mark.parametrize(
    "a", [p * 2, -p, np.nan * p, p[:1], p[:, 0], p[..., None], p.astype(complex)]
)
def test_bad_map(a):
    with pytest.raises(ValueError):
        check(a)


@pytest.mark.parametrize(
    "mask", [p, np.full_like(p, np.nan), p[..., None], np.flipud(p) > 0.99]
)
def test_bad_mask(mask):
    if mask.dtype == bool:
        assert check(mask=mask)["decision"] == "reject"
    else:
        with pytest.raises(ValueError):
            check(mask=mask)


def test_perturbation():
    with pytest.raises(ValueError):
        check(perturbed=p[:3])
    with pytest.raises(ValueError):
        check(perturbed=-p)
    assert extract(p, perturbed=p)["flip_dice"] == 1


def test_mismatch():
    with pytest.raises(ValueError):
        assess(p, calibrator=cal(), pipeline="other")


@pytest.mark.parametrize(
    "v,want", [(0.499, "reject"), (0.5, "review"), (0.89, "review"), (0.9, "accept")]
)
def test_threshold(v, want):
    m = cal()
    m["full"]["intercept"] = v
    result = check(model=m)
    assert result["decision"] == want
    assert json.loads(json.dumps(result, allow_nan=False))["pipeline"] == PIPE


@pytest.mark.parametrize(
    "key,val",
    [("std", [0]), ("coef", []), ("mean", [float("nan")]), ("features", ["unknown"])],
)
def test_invalid_model(key, val):
    m = cal()
    m["full"][key] = val
    with pytest.raises(ValueError):
        check(model=m)


def test_fallback():
    m = cal()
    m["full"]["features"] = ["flip_dice"]
    with pytest.raises(ValueError):
        check(model=m)
    m["no_flip"] = {**cal()["full"], "thresholds": {"pass_at": 0.99, "reject_at": 0.7}}
    assert check(model=m)["decision"] == "review"
    assert check(model=m, perturbed=p)["decision"] == "accept"


def test_fit():
    data = [{"area": i / 30} for i in range(1, 21)]
    labels = np.linspace(0.5, 0.99, len(data))
    groups = np.repeat(np.arange(5), 4)
    model = fit(data, labels, groups=groups, pipeline=PIPE, features=["area"])
    assert model["n_groups"] == 5
    check(model=json.loads(json.dumps(model, allow_nan=False)))
    with pytest.raises(ValueError, match="feature"):
        fit(
            [{"area": [r["area"]]} for r in data],
            labels,
            groups=groups,
            pipeline=PIPE,
            features=["area"],
        )
    for bad in [None, [""] * 20, [1] * 20, groups[1:]]:
        with pytest.raises(ValueError):
            fit(data, labels, groups=bad, pipeline=PIPE, features=["area"])
    for bad in [labels * 2, labels * np.nan, labels[:-1], np.ones(20)]:
        with pytest.raises(ValueError):
            fit(data, bad, groups=groups, pipeline=PIPE, features=["area"])


def test_disjoint():
    m = np.zeros_like(p)
    m[:8, :8] = 1
    with pytest.raises(ValueError, match="do not overlap"):
        check(mask=m)


def test_cli(tmp_path, capsys):
    from usglumis.__main__ import main

    data = tmp_path / "data.csv"
    model = tmp_path / "cal.json"
    prob = tmp_path / "prob.npy"
    data.write_text(
        "area,dice,group\n"
        + "".join(f"{i / 30},{0.5 + i / 50},{i // 4}\n" for i in range(1, 21))
    )
    main(
        [
            "fit",
            str(data),
            str(model),
            "--pipeline",
            PIPE,
            "--features",
            "area",
            "--group",
            "group",
        ]
    )
    np.save(prob, p)
    args = ["check", str(prob), "--calibrator", str(model), "--pipeline", PIPE]
    main(args)
    assert json.loads(capsys.readouterr().out)["decision"] in {
        "reject",
        "review",
        "accept",
    }
    np.save(prob, -p)
    with pytest.raises(SystemExit) as error:
        main(args)
    assert error.value.code == 2


def test_dual_fit():
    rows = [{"area": i / 30, "flip_dice": (i / 30) ** 2} for i in range(1, 21)]
    model = fit(
        rows,
        np.linspace(0.5, 0.99, 20),
        groups=np.repeat(np.arange(5), 4),
        pipeline=PIPE,
        features=["area", "flip_dice"],
    )
    assert check(model=model)["branch"] == "no_flip"
    assert check(model=model, perturbed=p)["branch"] == "full"


@pytest.mark.parametrize("dtype", [bool, int, np.uint8])
def test_binary_is_not_probability(dtype):
    a = (p > 0.5).astype(dtype)
    for call in (check, extract):
        with pytest.raises(ValueError, match="floating-point"):
            call(a)
    with pytest.raises(ValueError, match="floating-point"):
        check(perturbed=a)
    assert check(mask=a)["decision"] == "accept"


@pytest.mark.parametrize(
    "prob", [np.zeros_like(p), np.ones_like(p), np.eye(64), np.full_like(p, 0.09)]
)
def test_calibration_excludes_structural_rejects(prob):
    from usglumis import DegenerateMaskError

    with pytest.raises(DegenerateMaskError, match=check(prob)["reason"]):
        extract(prob)


def test_native_grid_mask_digest_and_flip():
    import hashlib

    from usglumis import default_mask

    prob = np.zeros((32, 32), dtype=np.float32)
    prob[8:24, 8:24] = 0.95
    mask = np.repeat(np.repeat(default_mask(prob), 2, axis=0), 2, axis=1)
    r = check(prob, mask=mask, perturbed=prob)
    digest = hashlib.sha256(
        np.array([64, 64], dtype="<i8").tobytes() + np.packbits(mask).tobytes()
    ).hexdigest()
    assert r["mask_sha256"] == digest
    assert all(np.isfinite(v) for v in r["features"].values())
    assert r["features"]["flip_dice"] > 0.99
    assert (
        check(prob)["mask_sha256"]
        == check(prob, mask=default_mask(prob))["mask_sha256"]
    )
    other = np.zeros_like(mask)
    other[:8, :8] = True
    for call in (check, extract):
        with pytest.raises(ValueError, match="overlap"):
            call(prob, mask=other, perturbed=prob)


def test_scalar_and_group_validation():
    with pytest.raises(ValueError, match="group"):
        fit(
            [{"area": i} for i in range(3)],
            [0.3, 0.5, 0.8],
            groups=[True, False, 2],
            pipeline=PIPE,
            features=["area"],
        )
    m = cal()
    m["thresholds"].update(reject_at=np.float32(0.4), pass_at=np.float64(0.8))
    m["full"]["intercept"] = np.float32(0.9)
    assert json.loads(json.dumps(check(model=m)))["decision"] == "accept"
    m["full"]["intercept"] = True
    with pytest.raises(ValueError):
        check(model=m)


@pytest.mark.parametrize("flag", [True, False, np.bool_(True)])
def test_fit_boolean_values(flag):
    rows = [{"area": i / 20} for i in range(20)]
    labels = np.linspace(0.45, 0.96, 20).tolist()
    args = {"features": ["area"], "groups": range(20), "pipeline": PIPE}
    for values in [[flag] + labels[1:], [flag, False] * 10]:
        with pytest.raises(ValueError, match="Dice"):
            fit(rows, values, **args)
    rows[0]["area"] = flag
    with pytest.raises(ValueError, match="feature"):
        fit(rows, labels, **args)


def test_fit_group_iterator():
    rows = [{"area": i / 20} for i in range(20)]
    cal = fit(
        rows,
        np.linspace(0.45, 0.96, 20),
        groups=(i // 4 for i in range(20)),
        pipeline=PIPE,
        features=["area"],
    )
    assert cal["n_groups"] == 5 and cal["n_samples"] == 20

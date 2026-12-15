import json
from pathlib import Path

import numpy as np
import pytest
from scipy.stats import binom

from usglumis import calibrate_risk, risk_decision, select_quality


def policy(n, **kwargs):
    args = {
        "groups": range(n),
        "pipeline": "demo",
        "thresholds": [0.8, 0.5],
        "target": 0.05,
    }
    args.update(kwargs)
    return calibrate_risk(np.full(n, 0.8), np.zeros(n, bool), **args)


def test_zero_failures_minimum():
    assert policy(58)["threshold"] is None
    p = policy(59)
    assert p["threshold"] == 0.5
    assert p["checks"][0]["upper"] == pytest.approx(1 - 0.05 ** (1 / 59))
    assert risk_decision(0.5, policy=p, pipeline="demo") == "accept"
    assert risk_decision(0.49999, policy=p, pipeline="demo") == "review"
    assert risk_decision(None, policy=p, pipeline="demo") == "review"
    assert risk_decision(1, policy=policy(58), pipeline="demo") == "review"
    with pytest.raises(ValueError):
        risk_decision(0.95, policy=p, pipeline="other")
    with pytest.raises(ValueError):
        risk_decision(np.nan, policy=p, pipeline="demo")


def test_stop_on_first_failure():
    p = policy(100, thresholds=[0.9, 0.7])
    assert len(p["checks"]) == 1 and p["status"] == "review_all"
    x = [0.95] * 60 + [0.8] * 30 + [0.7] * 50
    y = [False] * 60 + [True] * 30 + [False] * 50
    p = calibrate_risk(
        x,
        y,
        groups=range(len(x)),
        pipeline="demo",
        thresholds=[0.9, 0.8, 0.7],
        target=0.05,
    )
    assert len(p["checks"]) == 2 and p["threshold"] == 0.9
    assert binom.cdf(30, 90, p["checks"][1]["upper"]) == pytest.approx(0.05)
    p["threshold"] = 0.7
    with pytest.raises(ValueError):
        risk_decision(0.8, policy=p, pipeline="demo")


@pytest.mark.parametrize(
    "invalid",
    [
        {"thresholds": []},
        {"thresholds": [0.2, 0.3]},
        {"thresholds": [0.4, 0.4]},
        {"thresholds": [float("nan")]},
        {"groups": [1, "1"]},
        {"target": 0},
        {"confidence": 1},
    ],
)
def test_invalid(invalid):
    with pytest.raises(ValueError):
        policy(2, **invalid)


def test_selection():
    result = select_quality(
        {"perfect": [1, 0, 0, 1], "ties": [1] * 4},
        [False, True, True, False],
        groups=range(4),
    )
    assert result["score"] == "perfect"
    assert result["aurc"]["ties"] == 0.5
    assert result["aurc"]["perfect"] == pytest.approx((1 / 3 + 1 / 2) / 4)
    with pytest.raises(ValueError):
        select_quality({"single": [0, 1]}, [True, True], groups=[1, 2])


def test_released_bounds_and_no_false_zero_risk():
    data = json.loads(
        (
            Path(__file__).resolve().parents[1] / "benchmarks/risk_results.json"
        ).read_text()
    )
    for source in ["FP", "UCL"]:
        study = data[source]
        for name in ["fixed", "matched_full", "auto"]:
            for level in ["0.05", "0.1", "0.2"]:
                row = study[name][level]
                p = row["policy"]
                expected = (
                    "accept"
                    if p["threshold"] is not None and 0.9 >= p["threshold"]
                    else "review"
                )
                assert risk_decision(0.9, policy=p, pipeline=p["pipeline"]) == expected
                truncated = p.copy()
                del truncated["grid"]
                with pytest.raises(ValueError):
                    risk_decision(0.9, policy=truncated, pipeline=p["pipeline"])
                for step in p["checks"]:
                    assert binom.cdf(
                        step["failures"], step["kept"], step["upper"]
                    ) == pytest.approx(0.05)
                if p["threshold"] is None:
                    assert row["all"]["kept"] == 0 and row["all"]["risk"] is None
        assert (
            study["fixed"]["0.05"]["policy"]["groups"]
            == study["auto"]["0.05"]["policy"]["groups"] + study["n_selection"]
        )


def test_group_bool_and_numpy_parameters():
    with pytest.raises(ValueError, match="group"):
        policy(3, groups=[True, False, 2])
    p = policy(100, target=np.float64(0.05), confidence=np.float32(0.95))
    assert (
        risk_decision(
            np.float32(0.9), policy=json.loads(json.dumps(p)), pipeline="demo"
        )
        == "accept"
    )


@pytest.mark.parametrize("score", [None, 0.99])
@pytest.mark.parametrize("n", [10, 100])
@pytest.mark.parametrize(
    "field",
    [
        "pipeline",
        "checks",
        "groups",
        "threshold",
        "target",
        "confidence",
        "grid",
        "status",
    ],
)
def test_incomplete_policy(n, score, field):
    r = policy(n)
    del r[field]
    with pytest.raises(ValueError):
        risk_decision(score, policy=r, pipeline="demo")


def test_invalid_record_paths():
    for invalid in [None, {}, [], False]:
        with pytest.raises(ValueError):
            risk_decision(None, policy=invalid, pipeline="demo")
    for field, value in [
        ("upper", 0.9),
        ("threshold", 0.85),
        ("failures", -1),
        ("kept", 101),
        ("kept", 99),
        ("kept", True),
    ]:
        r = policy(100)
        r["checks"][1][field] = value
        with pytest.raises(ValueError):
            risk_decision(0.9, policy=r, pipeline="demo")
    r = policy(100)
    r["checks"].pop()
    r["threshold"] = 0.8
    with pytest.raises(ValueError, match="incomplete"):
        risk_decision(None, policy=r, pipeline="demo")
    r = policy(10)
    r["checks"][0]["upper"] = 0
    with pytest.raises(ValueError):
        risk_decision(None, policy=r, pipeline="demo")
    r = policy(10)
    r["checks"].append({**r["checks"][0], "threshold": 0.5})
    with pytest.raises(ValueError, match="after first"):
        risk_decision(0.8, policy=r, pipeline="demo")


@pytest.mark.parametrize("cutoff", [0.8, 0.9])
def test_invalid_grid_even_when_checks_match(cutoff):
    r = policy(100)
    r["grid"][1] = r["checks"][1]["threshold"] = r["threshold"] = cutoff
    with pytest.raises(ValueError, match="grid"):
        risk_decision(None, policy=r, pipeline="demo")

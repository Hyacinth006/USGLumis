"""Checks for ties, ranking direction, resampling and split separation."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

BENCH = Path(__file__).resolve().parents[1] / "benchmarks"
sys.path.insert(0, str(BENCH))
from compare import cumulative, operating_points, paired_auc


def test_ties_use_expected_outcomes():
    s = np.array([1, 3, 3, 2])
    y = np.array([[1, 3], [1, 7], [0, 1], [0, 4]])
    expected = np.array([[0.5, 4], [0.5, 4], [1 / 3, 4], [0.5, 3.75]])
    for order in (np.arange(4), np.arange(3, -1, -1)):
        np.testing.assert_allclose(cumulative(s[order], y[order]), expected)
    np.testing.assert_allclose(cumulative(np.ones(4), y), np.tile(y.mean(0), (4, 1)))
    with pytest.raises(ValueError):
        cumulative([1, 2, 3, np.nan], y)


def test_shared_bootstrap_and_direction():
    bad = np.array([False, True] * 6)
    scores = (~bad).astype(float)
    results = paired_auc(
        {"gate": scores, "same": scores, "constant": scores * 0, "worse": 1 - scores},
        bad,
        np.repeat(np.arange(6), 2),
        draws=100,
    )
    assert results["same"]["delta_ci"] == [0, 0]
    assert results["constant"]["delta_ci"] == [0.5, 0.5]
    assert results["worse"]["delta_ci"] == [1, 1]
    assert results["gate"]["draws"] == 100


def test_train_thresholds_exclude_group_pixel_and_device():
    def row(g, h, s, f="Voluson"):
        return {"group": g, "digest": h, "frozen": s, "family": f}

    cal = [
        row("x", 1, 1),
        row("y", 0, 1),
        row("z", 2, 1, "Aloka"),
        row("a", 3, 0.25),
        row("b", 4, 0.75),
    ]
    test = [{**row("x", 0, 0.5), "dice": 0.85, "ape": 7}]
    r = operating_points(cal, test)
    assert r["train_n"] == 2
    assert r["points"]["50"] == {"threshold": 0.5, "kept": 1, "failures": 0, "ape": 7}
    assert r["points"]["20"]["ape"] is None


@pytest.mark.parametrize("ds", ["FP", "UCL", "hip", "medsam", "ultrasam"])
def test_comparison_reproduces_original_masks(ds):
    results = json.loads((BENCH / "results.json").read_text())
    report = json.loads((BENCH / "comparison.json").read_text())[ds]
    original = (
        results["head"][ds]["frozen"] if ds in results["head"] else results["hip"][ds]
    )
    assert report["n"] == original["n"]
    gate = report["methods"]["gate"]
    assert gate["auc"] == original["failure_auc"]
    if "failure_auc_ci" in original:
        assert gate["auc_ci"] == original["failure_auc_ci"]
    if "sam_failure_auc" in original:
        assert report["methods"]["native"]["auc"] == original["sam_failure_auc"]
    for method in report["methods"].values():
        last = method["points"]["100"]
        assert last["expected_failures"] == original["bad"]
        assert last["dice"] == original["off"]["mean_dice"]
        if "ape" in last:
            assert last["ape"] == original["off"]["mean_ape_pct"]
        assert 0 <= method["aurc"] <= 1

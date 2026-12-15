import json
import sys
from pathlib import Path

import numpy as np
import pytest

BENCH = Path(__file__).resolve().parents[1] / "benchmarks"
sys.path.insert(0, str(BENCH))
from analyze import auc, clusters, summary
from sam_gate import check_final, selected_output


def test_auc_direction_and_ties():
    y = np.array([True, True, False, False])
    assert auc(np.array([0, 1, 2, 3]), y) == 1
    assert auc(np.ones(4), y) == 0.5
    assert auc(np.arange(4), ~y) == 0
    assert auc(np.arange(4), np.ones(4, dtype=bool)) is None


def test_cluster_duplicates():
    rows = [{"group": g, "digest": h} for g, h in zip("abbcd", "xxyyz")]
    result = clusters(rows)
    assert len(set(result[:4])) == 1 and result[-1] != result[0]


def test_cutoff_and_coverage():
    rows = [{"group": "x", "dice": v} for v in (0.4, 0.84999, 0.85, 0.95)]
    r = summary(
        rows, [0.3, 0.8, 0.8, 0.98], ["reject", "review", "review", "accept"], 0.85
    )
    assert r["bad"] == 2 and r["A"]["kept"] == 3 and r["B"]["kept"] == 1
    assert r["B"]["blocked_good"] == 1 and r["A"]["kept_bad"] == 1


def test_sam_candidate_mask():
    logits = np.full((3, 18, 18), -3.0)
    logits[1, 3:12, 3:12] = 4
    scores = np.array([0.2, 0.9, 0.6])
    m, p, k = selected_output(logits, scores)
    assert k == 1 and m.sum() == 81 and np.array_equal(p > 0.5, m)
    cal = {
        "pipeline": "demo",
        "schema": 1,
        "full": {
            "features": ["area"],
            "mean": [0.0],
            "std": [1.0],
            "coef": [1.0],
            "intercept": 0.0,
        },
        "thresholds": {"reject_at": 0.1, "pass_at": 0.8},
    }
    target, result = check_final(logits, scores, calibrator=cal, pipeline="demo")
    assert (
        np.array_equal(m, target)
        and result["estimated_dice"] == 0.25
        and result["decision"] == "review"
    )
    with pytest.raises(ValueError):
        check_final(logits, scores, calibrator=cal, pipeline="wrong")
    with pytest.raises(ValueError):
        selected_output(logits > 0, scores)
    with pytest.raises(ValueError):
        selected_output(logits, scores[:2])


@pytest.mark.parametrize("name", ["FP", "UCL", "hip", "ultrasam", "medsam"])
def test_report_accounting(name):
    d = json.loads((BENCH / "results.json").read_text())
    row = d["head"][name]["frozen"] if name in d["head"] else d["hip"][name]
    assert sum(t["n"] for t in row["tiers"].values()) == row["n"]
    assert sum(t["below"] for t in row["tiers"].values()) == row["bad"]
    for p in ["A", "B"]:
        assert (
            row[p]["kept"] + row[p]["blocked_bad"] + row[p]["blocked_good"] == row["n"]
        )
        assert row[p]["blocked_bad"] + row[p]["kept_bad"] == row["bad"]
    assert row["B"]["kept"] == row["tiers"]["accept"]["n"]
    assert row["A"]["kept"] == row["n"] - row["tiers"]["reject"]["n"]


def test_fp_voluson_recalibration():
    fp = json.loads((BENCH / "results.json").read_text())["head"]["FP"]
    assert fp["voluson_calibration_n"] == 398
    row = fp["recalibrated_voluson_only"]
    assert sum(r["n"] for r in row["tiers"].values()) == row["n"] == 880
    assert sum(r["below"] for r in row["tiers"].values()) == row["bad"] == 378
    assert row["B"]["kept"] == row["tiers"]["accept"]["n"] == 458
    assert row["B"]["kept_bad"] == 50


def test_hard_rejects_excluded_from_rank_metrics():
    from analyze import evaluate, predict

    rows = [
        {"group": str(i), "dice": v, "decision": a, "frozen": s}
        for i, (v, a, s) in enumerate(
            [(0.6, "reject", None), (0.2, "reject", 0.2), (0.9, "accept", 0.9)]
        )
    ]
    assert predict(rows[0], {}) == (None, "reject")
    row = evaluate(rows)
    assert row["score_mae"] == 0 and row["hard_rejects"] == 1
    assert row["tiers"]["reject"]["n"] == 2 and row["failure_auc"] == 1
    assert evaluate(rows[:1])["score_mae"] is None


def test_unsupported_projection():
    import runpy

    split_attn = runpy.run_path(str(BENCH / "convert_ultrasam.py"))["split_attn"]

    with pytest.raises(ValueError, match="Fused"):
        split_attn({"attn.in_proj_weight": np.ones((12, 4))}, "attn")
    with pytest.raises(ValueError, match="separate"):
        split_attn({"attn.q_proj_weight": np.ones((4, 4))}, "attn")


def test_case_sensitive_directory_hash(tmp_path):
    from hashlib import sha256

    from input_hashes import digest

    lines = []
    for name, content in [("B.png", b"a"), ("a.png", b"b")]:
        (tmp_path / name).write_bytes(content)
        lines.append(f"{sha256(content).hexdigest()}  {name}\n")
    assert lines != sorted(lines)
    assert digest(tmp_path, {".png"}) == sha256("".join(lines).encode()).hexdigest()


def test_unscored_frames_in_scan_and_calibration():
    from analyze import train
    from scan_check import scan_summary

    counts = {"standard": {"accept": 1}, "substandard": {"reject": 2}}
    row = scan_summary(counts, [0.9, 0.2], [False, True])
    assert row["n"] == row["scored_n"] + row["hard_rejects"] == 3
    assert row["hard_rejects"] == 1 and row["scan_auc"] == 1.0
    assert scan_summary({"standard": {"reject": 1}}, [], [])["scan_auc"] is None

    rows = [{"area": i / 20, "dice": (i + 1) / 20, "group": str(i)} for i in range(20)]
    cal = train([*rows, {"frozen": None}], ["area"], "demo")
    assert cal["n_samples"] == 20

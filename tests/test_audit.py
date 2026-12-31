import json

import numpy as np
import pytest

from usglumis import audit_gate


def test_incremental_counts():
    result = audit_gate(
        ["reject", "accept", "review", "reject", "review"],
        [0.1, 0.4, 0.8, 0.9, 0.3],
        failure_below=0.8,
        baseline_kept=np.array([False, True, True, True, True]),
    )
    assert result["baseline_excluded"] == 1
    assert result["baseline"]["failure_fraction"] == 0.5
    assert result["reject_only"]["bad_blocked"] == 0
    assert result["reject_only"]["good_withheld"] == 1
    assert result["accept_only"]["bad_blocked"] == 1
    assert result["accept_only"]["good_withheld"] == 2
    assert result["accept_only"]["coverage"] == 0.25
    assert result["tiers"]["review"] == {"bad": 1, "good": 1}
    json.dumps(result, allow_nan=False)


def test_empty_denominators():
    for keep in (True, False):
        report = audit_gate(["reject"], [0.1], baseline_kept=[keep], failure_below=0.85)
        assert report["accept_only"]["failure_fraction"] is None
        assert report["accept_only"]["coverage"] == (0.0 if keep else None)


@pytest.mark.parametrize("d,y,k,t", [
    ([], [], [], 0.5), (["accept"], [], [True], 0.5),
    (["reject"], [0.1], [], 0.5), (["typo"], [0.2], [True], 0.5),
    (["reject"], [np.nan], [True], 0.5), (["reject"], [1.1], [False], 0.5),
    (["accept"], [0.9], [1], 0.5), (["review"], [True], [True], 0.5),
    (["review"], [0.1], [True], False), (["accept"], [0.8], [True], -1),
])
def test_invalid(d, y, k, t):
    with pytest.raises(ValueError):
        audit_gate(d, y, failure_below=t, baseline_kept=k)


def test_noniterable_and_missing_reference():
    with pytest.raises(ValueError, match="iterable"):
        audit_gate(["accept"], None, failure_below=0.85)
    with pytest.raises(ValueError, match="observed Dice"):
        audit_gate(["reject"], [None], failure_below=0.85, baseline_kept=[False])


def test_audit_example_handles_blank_lines(tmp_path):
    import subprocess
    import sys
    from pathlib import Path

    path = tmp_path / "cache.jsonl"
    path.write_text('\n{"decision":"review","dice":0.9,"note":"测试"}\n  \n', encoding="utf-8-sig")
    example = Path(__file__).resolve().parents[1] / "examples" / "audit.py"
    result = subprocess.check_output(
        [sys.executable, "-c",
         "import runpy,sys;sys.argv=sys.argv[1:];runpy.run_path(sys.argv[0],run_name='__main__')",
         str(example), str(path)], cwd=example.parents[1], text=True
    )
    assert json.loads(result)["tiers"]["review"]["good"] == 1

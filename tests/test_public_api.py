"""Check the public module interface without any external data."""

import json
import subprocess
import sys
from pathlib import Path

import usglumis

ROOT = Path(__file__).resolve().parents[1]


def test_public_api():
    assert all(callable(getattr(usglumis, name)) for name in usglumis.__all__)


def test_module_help():
    output = subprocess.check_output(
        [sys.executable, "-m", "usglumis", "--help"], cwd=ROOT, text=True
    )
    assert "usglumis" in output and "fit" in output and "check" in output


def test_cli_rejects_nonfinite(tmp_path):
    import numpy as np

    prob = tmp_path / "bad.npy"
    np.save(prob, np.full((4, 4), np.nan))
    model = tmp_path / "cal.json"
    model.write_text(
        json.dumps(
            {
                "schema": 1,
                "pipeline": "demo",
                "thresholds": {"reject_at": 0.5, "pass_at": 0.9},
                "full": {
                    "features": ["area"],
                    "mean": [0],
                    "std": [1],
                    "coef": [1],
                    "intercept": 0,
                },
            }
        )
    )
    run = subprocess.run(
        [
            sys.executable,
            "-m",
            "usglumis",
            "check",
            str(prob),
            "--calibrator",
            str(model),
            "--pipeline",
            "demo",
        ],
        text=True,
        cwd=ROOT,
        capture_output=True,
        check=False,
    )
    assert run.returncode != 0 and not run.stdout and "finite" in run.stderr


def test_cli_mask_flip_and_valid_rejection(tmp_path):
    import numpy as np

    p = np.zeros((32, 32))
    p[8:24, 8:24] = 0.9
    m = p > 0.5
    cal = {
        "schema": 1,
        "pipeline": "p",
        "full": {
            "features": ["flip_dice"],
            "coef": [1],
            "intercept": 0,
            "mean": [0],
            "std": [1],
        },
        "thresholds": {"reject_at": 0.3, "pass_at": 0.8},
    }
    model = tmp_path / "c.json"
    model.write_text(json.dumps(cal))
    prob = tmp_path / "p.npy"
    mask = tmp_path / "m.npy"
    np.save(prob, p)
    for current, expected in [(m, "accept"), (np.zeros_like(m), "reject")]:
        np.save(mask, current)
        run = subprocess.run(
            [
                sys.executable,
                "-m",
                "usglumis",
                "check",
                str(prob),
                "--mask",
                str(mask),
                "--perturbed",
                str(prob),
                "--calibrator",
                str(model),
                "--pipeline",
                "p",
            ],
            cwd=ROOT,
            text=True,
            capture_output=True,
            check=True,
        )
        assert json.loads(run.stdout)["decision"] == expected

"""Synthetic example. Independent splits, scores and calibration data."""

import numpy as np

from usglumis import calibrate_risk, risk_decision, select_quality


def sample(rng, n):
    quality = rng.uniform(size=n)
    return {
        "shape": quality + rng.normal(0, 0.05, n),
        "noise": rng.uniform(size=n),
    }, quality < 0.65


if __name__ == "__main__":
    rng = np.random.default_rng(1215)
    dev, y = sample(rng, 200)
    picked = select_quality(dev, y, groups=range(200))
    name = picked["score"]
    pipe = "synthetic-v1/" + name
    scores, bad = sample(rng, 500)
    policy = calibrate_risk(
        scores[name],
        bad,
        groups=range(200, 700),
        thresholds=[0.85, 0.8, 0.75, 0.7, 0.65, 0.6],
        target=0.05,
        pipeline=pipe,
    )
    print(picked)
    print(policy)
    new, _ = sample(rng, 1)
    print(risk_decision(new[name][0], policy=policy, pipeline=pipe))

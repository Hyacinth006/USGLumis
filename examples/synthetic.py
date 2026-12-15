"""End-to-end exercise using only simulated circles. No downloads or patient data."""

import json

import numpy as np

from usglumis import assess, extract, fit


def circle(radius):
    y, x = np.mgrid[-32:32, -32:32]
    return x * x + y * y <= radius * radius


def main():
    rows = []
    dice = []
    groups = []
    for i in range(40):
        # Eight simulated groups, with progressively more undersegmentation.
        target = circle(22)
        m = circle(9 + i % 5 * 3)
        prob = np.where(m, 0.75 + i % 5 * 0.05 + i // 5 * 0.001, 0.03)
        rows.append(extract(prob, m))
        dice.append(float(2 * (m & target).sum() / (m.sum() + target.sum())))
        groups.append(i // 5)
    pipeline = "synthetic-circles/v1"
    cal = fit(
        rows, dice, groups=groups, features=["area", "fg_entropy"], pipeline=pipeline
    )
    p = np.where(circle(19), 0.92, 0.03)
    print(
        json.dumps(
            assess(p, calibrator=cal, pipeline=pipeline), indent=2, allow_nan=False
        )
    )


if __name__ == "__main__":
    main()

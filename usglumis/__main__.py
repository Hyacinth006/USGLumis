"""Command-line access to the same grouped fit and assessment functions."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from . import assess, fit


def main(argv=None):
    parser = argparse.ArgumentParser(prog="usglumis")
    sub = parser.add_subparsers(dest="command", required=True)
    train = sub.add_parser("fit", help="Grouped calibration from a labelled CSV")
    train.add_argument("csv", type=Path)
    train.add_argument("output", type=Path)
    train.add_argument("--features", required=True, nargs="+")
    train.add_argument("--group", required=True, help="name of subject or group column")
    check = sub.add_parser(
        "check", help="Check a native probability map and optional final mask"
    )
    check.add_argument("prob", type=Path)
    check.add_argument("--mask", type=Path)
    check.add_argument("--perturbed", type=Path)
    check.add_argument("--calibrator", type=Path, required=True)
    for p in [train, check]:
        p.add_argument("--pipeline", required=True)
    args = parser.parse_args(argv)
    try:
        if args.command == "fit":
            with args.csv.open(encoding="utf-8-sig", newline="") as f:
                rows = list(csv.DictReader(f))
            model = fit(
                rows,
                [float(r["dice"]) for r in rows],
                groups=[r[args.group] for r in rows],
                features=args.features,
                pipeline=args.pipeline,
            )
            args.output.write_text(
                json.dumps(model, allow_nan=False, indent=2) + "\n", encoding="utf-8"
            )
        else:

            def load(path):
                return np.load(path, allow_pickle=False) if path else None

            model = json.loads(args.calibrator.read_text(encoding="utf-8"))
            result = assess(
                load(args.prob),
                load(args.mask),
                load(args.perturbed),
                calibrator=model,
                pipeline=args.pipeline,
            )
            print(json.dumps(result, allow_nan=False))
    except (ValueError, KeyError, OSError, TypeError, ArithmeticError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()

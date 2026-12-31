"""Retrospective evaluation of mask selection on labelled frames."""

import numpy as np

from .core import _number


def audit_gate(decisions, dice, *, failure_below, baseline_kept=None):
    """Count changes relative to a frozen downstream pipeline without this gate.

    Supply aligned, nonempty sequences, one entry per frame. Decisions are
    strings from assess(). Dice must be observed reference overlaps, including
    for withheld frames. A score exactly at failure_below counts as good.
    baseline_kept indicates which frames would yield a candidate without
    this gate. By default every frame would. Even excluded frames require
    valid decisions and measured Dice. For frames without masks, report the
    missing count separately and omit them from all three input sequences.
    Results are descriptive counts.
    """
    if not _number(failure_below) or not 0 <= failure_below <= 1:
        raise ValueError("failure_below must be in [0, 1]")
    if isinstance(decisions, (str, bytes)):
        raise ValueError("supply one decision per frame")
    try:
        decisions, dice = list(decisions), list(dice)
        n = len(decisions)
        eligible = [True] * n if baseline_kept is None else list(baseline_kept)
    except TypeError as exc:
        raise ValueError("expected iterable frame sequences") from exc
    if not n or len(dice) != n or len(eligible) != n:
        raise ValueError("expected nonempty, aligned frame sequences")
    tiers = {key: {"bad": 0, "good": 0} for key in ("accept", "review", "reject")}
    for decision, value, keep in zip(decisions, dice, eligible):
        if not isinstance(decision, str) or decision not in tiers:
            raise ValueError("unknown decision")
        if not _number(value) or not 0 <= value <= 1:
            raise ValueError("expected observed Dice in [0, 1]")
        if not isinstance(keep, (bool, np.bool_)):
            raise ValueError("baseline_kept requires booleans")
        if keep:
            tiers[decision]["bad" if value < failure_below else "good"] += 1

    bad = sum(t["bad"] for t in tiers.values())
    good = sum(t["good"] for t in tiers.values())
    total = bad + good

    def policy(withheld):
        blocked = sum(tiers[k]["bad"] for k in withheld)
        lost = sum(tiers[k]["good"] for k in withheld)
        kept = total - blocked - lost
        return {
            "bad_blocked": blocked,
            "good_withheld": lost,
            "bad_kept": bad - blocked,
            "good_kept": good - lost,
            "kept": kept,
            "coverage": kept / total if total else None,
            "failure_fraction": (bad - blocked) / kept if kept else None,
        }

    return {
        "frames": n,
        "failure_below": float(failure_below),
        "baseline_excluded": n - total,
        "tiers": tiers,
        "baseline": policy(()),
        "reject_only": policy(("reject",)),
        "accept_only": policy(("reject", "review")),
    }

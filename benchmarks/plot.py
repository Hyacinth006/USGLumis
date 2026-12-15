"""Render aggregate test-set strata. Does not read images or case records."""

import json
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

ROOT = Path(__file__).resolve().parent
BLUE = "#173654"
GREY = "#485F74"
TEAL = "#147D75"
ORANGE = "#C85027"
BG = "#F4F7FA"


def render():
    data = json.loads((ROOT / "results.json").read_text())["head"]
    fig = plt.figure(figsize=(10.6, 5.0), facecolor=BG)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.axis("off")

    def put(x, y, label, size=11, color=BLUE, weight="normal", ha="left"):
        ax.text(
            x, y, label, fontsize=size, color=color, weight=weight, va="center", ha=ha
        )

    put(
        0.045,
        0.918,
        "How often was the mask below the quality cutoff?",
        19,
        weight="bold",
    )
    put(
        0.045,
        0.836,
        "Frozen HC18 calibration  ·  Official test splits  ·  Reference ellipse Dice < 0.85",
        11,
        GREY,
    )
    for j, (name, title) in enumerate([("FP", "Fetal Planes"), ("UCL", "UCL")]):
        stats = data[name]["frozen"]
        x = 0.045 + j * 0.49
        put(x, 0.708, f"{title}   /   {stats['n']} frames", 13, weight="bold")
        for i, key in enumerate(("reject", "review", "accept")):
            row = stats["tiers"][key]
            n, k = row["n"], row["below"]
            y = 0.595 - i * 0.155
            put(x, y, key.capitalize(), 11, weight="bold")
            put(x + 0.428, y, f"{k} / {n}   ({k / n:.1%})", 11, ha="right")
            ax.add_patch(Rectangle((x, y - 0.078), 0.428, 0.042, color=TEAL, lw=0))
            ax.add_patch(
                Rectangle((x, y - 0.078), 0.428 * k / n, 0.042, color=ORANGE, lw=0)
            )
    for x, c, label in [(0.045, ORANGE, "Below 0.85"), (0.201, TEAL, "At least 0.85")]:
        ax.add_patch(Rectangle((x, 0.078), 0.014, 0.03, color=c, lw=0))
        put(x + 0.022, 0.093, label, 10)
    put(
        0.956,
        0.093,
        "Bars show shares within each decision, not coverage.",
        10,
        GREY,
        ha="right",
    )
    fig.savefig(ROOT / "tiers.png", dpi=160, metadata={"Software": "USGLumis"})
    plt.close(fig)


if __name__ == "__main__":
    render()

"""Render the two README figures using only aggregate results."""

import json

from matplotlib import colors
from matplotlib.ticker import PercentFormatter
from plot import BG, BLUE, GREY, ORANGE, ROOT, TEAL, Rectangle, plt


def canvas(title, subtitle, height):
    fig = plt.figure(figsize=(11.4, height), facecolor=BG)

    def label(x, y, s, size=11, color=BLUE, weight="normal", ha="left"):
        fig.text(x, y, s, fontsize=size, color=color, weight=weight, ha=ha, va="center")

    label(0.04, 0.928, title, 19, weight="bold")
    label(0.04, 0.856, subtitle, 11, GREY)
    return fig, label


def save(fig, name):
    fig.savefig(ROOT / name, dpi=170, metadata={"Software": "USGLumis"})
    plt.close(fig)


def grid(data):
    fig, label = canvas(
        "How well does each score flag poor masks?",
        "Failure AUROC   /   Higher is better   ·   Compare within each column   ·   Bold marks the highest score",
        6.55,
    )
    items = [
        ("gate", "USGLumis"),
        ("no_flip", "Without flip"),
        ("compactness", "Compactness"),
        ("entropy", "Foreground entropy"),
        ("mean_prob", "Mean probability"),
        ("max_prob", "Peak probability"),
        ("flip", "Flip consistency"),
        ("lcc_ratio", "Largest component"),
        ("ambiguity", "Ambiguity"),
        ("sharpness", "Sharpness"),
        ("native", "Native SAM score"),
    ]
    titles = [
        ("FP", "Fetal Planes"),
        ("UCL", "UCL"),
        ("hip", "Hip U-Net"),
        ("ultrasam", "UltraSam"),
        ("medsam", "MedSAM"),
    ]
    cmap = colors.LinearSegmentedColormap.from_list(
        "score", ["#eff3f7", "#c3e1dd", "#58afa4", "#07665e"]
    )
    for i, (_, text) in enumerate(items):
        label(
            0.04,
            0.673 - i * 0.05,
            text,
            11,
            TEAL if i == 0 else BLUE,
            "bold" if i == 0 else "normal",
        )
    for j, (name, title) in enumerate(titles):
        x = 0.324 + j * 0.139 + (0.014 if j > 1 else 0)
        stats = data[name]
        label(x, 0.785, title, 11, weight="bold", ha="center")
        label(
            x, 0.741, f"{stats['failures']} / {stats['n']} low", 10, GREY, ha="center"
        )
        best = max(m["auc"] for m in stats["methods"].values())
        for i, (key, _) in enumerate(items):
            y = 0.673 - i * 0.05
            if key not in stats["methods"]:
                label(x, y, "—", 11, GREY, ha="center")
                continue
            v = stats["methods"][key]["auc"]
            fig.add_artist(
                Rectangle(
                    (x - 0.068, y - 0.023),
                    0.136,
                    0.046,
                    transform=fig.transFigure,
                    color=cmap((v - 0.5) * 2),
                    lw=0,
                    zorder=0,
                )
            )
            label(
                x,
                y,
                f"{v:.3f}",
                11,
                "white" if v >= 0.895 else BLUE,
                "bold" if v == best else "normal",
                "center",
            )
    label(
        0.04,
        0.087,
        "Head  ·  Proxy Dice < 0.85, frozen HC18 scores.     Hip  ·  Mask Dice < 0.90, four held-out patients.",
        10,
        GREY,
    )
    label(
        0.04,
        0.044,
        "Hip failures are scarce for the U-Net and UltraSam. Dashes indicate unavailable comparisons.",
        10,
        GREY,
    )
    save(fig, "baselines.png")


def curves(data):
    stats = data["FP"]["methods"]
    fig, label = canvas(
        "What changes when you keep more frames?",
        "Fetal Planes   /   880 test frames   ·   Best scores retained first   ·   Lower is better on both charts",
        5.9,
    )
    methods = [
        ("gate", "USGLumis", TEAL, "-"),
        ("compactness", "Compactness", ORANGE, "--"),
        ("entropy", "Entropy", "#6554A4", "-."),
        ("flip", "Flip consistency", "#407DAB", ":"),
    ]
    for j, (metric, title, scale, limits) in enumerate(
        [
            ("risk", "Below Dice 0.85 among kept masks", 100, (-1.5, 46)),
            ("ape", "Mean absolute perimeter error", 1, (0, 7)),
        ]
    ):
        x = 0.08 + 0.49 * j
        ax = fig.add_axes([x, 0.223, 0.39, 0.475], facecolor=BG)
        label(x, 0.741, title, 12, weight="bold")
        ax.set(xlim=(5, 100), ylim=limits, xticks=[5, 20, 40, 60, 80, 100])
        ax.yaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=0))
        ax.xaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=0))
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.tick_params(axis="both", colors=GREY, length=0, labelsize=10, pad=6)
        ax.grid(axis="y", color="#DCE4EB", lw=0.85)
        ax.set_axisbelow(True)
        ax.axhline(
            stats["gate"]["points"]["100"][metric] * scale,
            color=GREY,
            lw=1.2,
            ls=(0, (3, 4)),
            label="Random (expected)",
        )
        for key, name, c, style in methods[::-1]:
            values = stats[key]["points"]
            xs = range(5, 101, 5)
            ys = [values[str(p)][metric] * scale for p in xs]
            ax.plot(
                xs, ys, lw=2.9 if key == "gate" else 2.05, color=c, ls=style, label=name
            )
        y = stats["gate"]["points"]["40"][metric] * scale
        ax.scatter(40, y, s=62, color=TEAL, edgecolor="white", zorder=10)
        ax.annotate(
            f"{y:.2f}%",
            (40, y),
            xytext=(0, 33 if j == 0 else -32),
            textcoords="offset points",
            ha="center",
            fontsize=11,
            weight="bold",
            color=TEAL,
            arrowprops={"arrowstyle": "-", "color": TEAL},
            bbox={"fc": BG, "ec": "none", "pad": 1},
        )
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(
        handles[::-1],
        labels[::-1],
        loc="center",
        bbox_to_anchor=(0.5, 0.111),
        ncol=5,
        fontsize=10,
        frameon=False,
        labelcolor=BLUE,
        columnspacing=1.5,
        handlelength=2.4,
    )
    label(
        0.5,
        0.045,
        "Horizontal axis  ·  Share of frames kept.  Dots mark 40% coverage (352 frames).  Reference from annotated diameters.",
        10,
        GREY,
        ha="center",
    )
    save(fig, "coverage.png")


if __name__ == "__main__":
    data = json.loads((ROOT / "comparison.json").read_text())
    grid(data)
    curves(data)

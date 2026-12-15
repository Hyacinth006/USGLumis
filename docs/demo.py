"""Render a synthetic example with USGLumis, Pillow and Matplotlib fonts."""

from pathlib import Path

import matplotlib
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import gaussian_filter

from usglumis import assess, extract, fit

ROOT = Path(__file__).parent
FONTS = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
PIPE = "synthetic-ellipses"
INK, MUTED = "#f2f7fe", "#a0b7cd"
COLORS = {"accept": "#50e1be", "review": "#ffc162", "reject": "#ff827f"}
Y, X = np.mgrid[:320, :460]
X = X - 230
Y = Y - 171
R = np.hypot(X / 147, Y / 96)


def prediction(scale, jitter=0):
    mask = R <= scale
    prob = np.where(mask, 0.57 + 0.4 * scale + jitter, 0.04)
    return prob, mask


def calibrate():
    rows, labels, groups = [], [], []
    for group in range(10):
        target = R <= (1 + (group - 4.5) * 0.002)
        for scale in np.linspace(0.45, 0.99, 12):
            prob, mask = prediction(scale, (group - 4.5) * 0.001)
            rows.append(extract(prob, mask))
            labels.append(2 * (mask & target).sum() / (mask.sum() + target.sum()))
            groups.append(group)
    return fit(
        rows, labels, groups=groups, pipeline=PIPE, features=["area", "fg_entropy"]
    )


def phantom():
    rng = np.random.default_rng(59)
    speckle = gaussian_filter(rng.rayleigh(size=R.shape), (0.56, 1.12))
    tissue = gaussian_filter(rng.normal(size=R.shape), 7)
    echo = 44 + 24 * (R > 1) + 260 * tissue + 117 * np.exp(-(((R - 1) / 0.045) ** 2))
    echo += 38 * np.exp(-(((Y + 0.08 * X) / 4) ** 2)) * (R < 0.8)
    fan = (np.abs(X) < (Y + 245) * 1.13) & (np.hypot(X, Y + 245) < 389)
    gray = np.where(fan, np.clip(echo * speckle**1.7, 0, 255), 7)
    return Image.fromarray(gray.astype("uint8")).convert("RGB")


def render():
    model = calibrate()
    bg = Image.new("RGB", (1020, 360), "#0c1929")
    bg.paste(phantom(), (20, 20))
    frames, durations = [], []
    values = [0.93, 0.64, 0.46]
    for i, start in enumerate(values):
        end = values[(i + 1) % len(values)]
        for j in range(12):
            scale = start + (end - start) * (1 - np.cos(np.pi * j / 12)) / 2
            result = assess(*prediction(scale), calibrator=model, pipeline=PIPE)
            decision, score = result["decision"], result["estimated_dice"]
            color = COLORS[decision]
            lo, hi = (result["thresholds"][k] for k in ("reject_at", "pass_at"))
            frame = bg.copy()
            draw = ImageDraw.Draw(frame, "RGBA")

            def label(x, y, text, size, fill=MUTED, bold=False, anchor="lm", draw=draw):
                font = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
                draw.text(
                    (x, y),
                    text,
                    font=ImageFont.truetype(str(FONTS / font), size),
                    fill=fill,
                    anchor=anchor,
                )

            a, b = 147 * scale, 96 * scale
            draw.ellipse(
                (250 - a, 191 - b, 250 + a, 191 + b),
                fill=color + "35",
                outline=color,
                width=3,
            )
            label(34, 42, "SIMULATED", 14, INK, True)
            label(515, 53, "MASK QUALITY", 17, MUTED, True)
            label(515, 119, decision.capitalize(), 51, color, True)
            label(961, 53, "Estimated Dice", 17, MUTED, False, "rm")
            label(961, 119, f"{score:.3f}", 42, INK, True, "rm")
            for (left, right), k in zip(
                [(0, lo), (lo, hi), (hi, 1)], ["reject", "review", "accept"]
            ):
                draw.rectangle(
                    (516 + 444 * left, 195, 513 + 444 * right, 204), fill=COLORS[k]
                )
            x = 515 + 444 * score
            draw.ellipse(
                (x - 10, 189, x + 10, 209), fill=INK, outline="#0c1929", width=3
            )
            for v in [0, lo, hi, 1]:
                label(515 + 444 * v, 230, f"{v:g}", 16, MUTED, False, "mm")
            draw.line((515, 263, 961, 263), fill="#273a4d")
            label(515, 305, "Foreground entropy", 18)
            label(
                961, 305, f"{result['features']['fg_entropy']:.3f}", 22, INK, True, "rm"
            )
            if j == 0:
                assert decision == ["accept", "review", "reject"][i]
                print(decision, score, lo, hi)
            frames.append(frame)
            durations.append(1750 if j == 0 else 80)
    frames[0].save(
        ROOT / "gate.gif",
        save_all=True,
        append_images=frames[1:],
        duration=durations,
        loop=0,
    )


if __name__ == "__main__":
    render()

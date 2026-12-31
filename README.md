# USGLumis

[![CI](https://github.com/Hyacinth006/USGLumis/actions/workflows/test.yml/badge.svg?branch=main)](https://github.com/Hyacinth006/USGLumis/actions/workflows/test.yml)
[![Latest release](https://img.shields.io/github/v/release/Hyacinth006/USGLumis?color=157a72)](https://github.com/Hyacinth006/USGLumis/releases/latest)
[![Code license MIT](https://img.shields.io/badge/code_license-MIT-1674ac)](LICENSE)
[![Data and weight licenses vary by source](https://img.shields.io/badge/data_%26_weights-source_specific-b6531c)](benchmarks/DATA_LICENSE.md)
[![Python 3.9 or newer](https://img.shields.io/badge/python-3.9%2B-1674ac)](#quick-start)

**Estimate the quality of ultrasound segmentation masks before using them for measurement.**

![Simulated ultrasound with changing masks. USGLumis accepts a mask at estimated Dice 0.940, requests review at 0.563 and rejects at 0.385.](docs/gate.gif)

*[Synthetic demo](docs/demo.py) · The mask and its confidence change together. USGLumis scores each prediction using thresholds fitted on simulated ellipses.*

USGLumis takes a probability map and a final 2D mask. It estimates the Dice overlap with a reference mask and returns `accept`, `review` or `reject`. Fit the estimator once on labelled outputs from your own segmentation pipeline. New predictions need no reference mask.

[Quick start](#quick-start) · [Calibration](#calibrate-on-your-own-masks) · [Benchmarks](#how-much-coverage-do-you-need) · [Risk targets](benchmarks/RISK.md) · [Citation](#citation-and-license)

## What passed the gate?

On **880 fetal head frames** from the GE Voluson family in Fetal Planes, **182 of 184 accepted masks** met the overlap cutoff. The gate accepted 20.9% of frames, sent 599 for review and rejected 97. Of the rejected masks, 96 fell below the cutoff.

![Low-quality masks by decision on Fetal Planes and UCL. In Fetal Planes, 99.0% of rejected masks and 1.1% of accepted masks fell below the cutoff.](benchmarks/tiers.png)

We fixed the estimator and thresholds on HC18 before evaluating these two test sets. A low-quality mask had Dice below 0.85 against a proxy ellipse reconstructed from annotated diameters. The bars show the fraction below the cutoff **within each decision**. Review time was not measured.

**Research use only.** USGLumis leaves the mask unchanged. A high score cannot confirm anatomy, measurement accuracy or clinical suitability.

## Quick start

Use Python 3.9 or later. Run these commands from the repository root in a virtual environment. Only NumPy and SciPy are required at runtime.

```sh
python -m pip install .
python examples/synthetic.py
python examples/risk.py
```

The [first example](examples/synthetic.py) calibrates on simulated circles and evaluates a new mask. Look for `"decision": "accept"` and an estimated Dice of about `0.84` in the JSON output. The [second example](examples/risk.py) selects a score and tests a risk target on a separate calibration split. Both run without downloading images or weights.

## How much coverage do you need?

For a batch of frames, rank masks by estimated Dice and retain a chosen fraction. This experiment uses a fixed budget, separate from the three decision tiers above.

At **40% coverage**, each method retained 352 of the same 880 Fetal Planes frames. USGLumis retained **13 low-quality masks**, compared with 27 for compactness and 30 for entropy. Mean absolute perimeter error was 3.61% in the selected subset and 6.28% across all frames. The other 528 frames were excluded from the subset.

![Coverage curves for four scores. At 40% coverage the USGLumis subset had 3.69% low-quality masks and 3.61% mean absolute perimeter error.](benchmarks/coverage.png)

The ranking depends on the score and the budget. At 20% coverage, entropy retained zero low-quality masks and USGLumis retained two. See the [coverage tables and threshold transfer results](benchmarks/COMPARISON.md).

## When does a simpler score work better?

On Fetal Planes, USGLumis achieved **0.934 AUROC** for detecting low-quality masks (95% cluster bootstrap interval 0.918–0.951). Compactness scored 0.907. The paired difference was +0.028 (95% interval +0.011 to +0.046). On UCL, compactness led 0.979 to 0.909 across 49 frames.

![AUROC for five settings. Compactness also outperformed USGLumis on MedSAM hip masks, 0.884 to 0.861.](benchmarks/baselines.png)

The hip benchmark covers just four patients. In a separate scan-quality check, the hip thresholds rejected all 51 images. Validate thresholds locally for each model and data source.

[Study design and scanner families](benchmarks/README.md) · [Aggregate data](benchmarks/comparison.json) · [Reproduction commands](benchmarks/README.md#reproduce)

## Calibrate on your own masks

Keep segmentation training, quality calibration and evaluation separate by subject where possible. Choose a pipeline ID that identifies the task, weights, preprocessing, orientation and mask postprocessing. Change it when any of these change.

The template below expects `calibration_records` with one probability map, final mask, measured Dice and subject ID per record. Use the Dice of **that exact mask**. Supply a new prediction as `prob` and `mask` for assessment.

```python
from usglumis import DegenerateMaskError, assess, extract, fit

# Each record includes the Dice of this exact mask and its subject ID.
rows, dice, subject_ids = [], [], []
hard_rejects = 0
for p, m, label, subject in calibration_records:
    try:
        features = extract(p, m)
    except DegenerateMaskError:
        hard_rejects += 1
        continue
    rows.append(features)
    dice.append(label)
    subject_ids.append(subject)

cal = fit(
    rows,
    dice,
    groups=subject_ids,
    pipeline="study-head",
    features=["fg_entropy", "compactness"],
)
result = assess(prob, mask, calibrator=cal, pipeline="study-head")
```

Use at least three distinct subject groups with integer or string IDs. Pass numeric Dice values in [0, 1] and nonconstant features. Boolean failure flags belong in risk calibration. Grouped cross-validation selects the ridge penalty by rank correlation.

### Input checks

- **Structural failures.** Empty, full or interior-free predictions raise `DegenerateMaskError` during extraction. Assessment rejects them without a score. Count them in total coverage and omit them from fitting. Keep other low-Dice predictions in the fit. Investigate any other input errors.
- **Probabilities.** Supply finite floating-point H×W arrays in [0, 1]. Casting a binary mask to float cannot recover confidence information.
- **Final mask.** Pass the same 0/1 or 0/255 mask used for measurement and keep its SHA-256 digest. If omitted, `usglumis.default_mask(prob)` reproduces the largest four-connected component of `prob > 0.5`.
- **Alignment.** Both grids must cover the same field of view. Undo padding, cropping and orientation changes first. Full-frame `scipy.ndimage.zoom(order=1)` cannot infer registration.
- **Flip consistency.** For `flip_dice`, map the flipped prediction back to the native probability grid. The estimator resizes it to mask resolution and applies the default component rule. Omit the feature or validate the comparison if your threshold or component policy differs. The optional no-flip fit has its own coefficients and cutoffs.

### Command line

Use a CSV with a numeric `dice` column, a subject column and one column per feature. Exclude structural failures before writing the CSV because the fitting step cannot inspect the original masks.

```sh
usglumis fit rows.csv model.json --pipeline study-head --group subject --features fg_entropy compactness
usglumis check prob.npy --mask mask.npy --calibrator model.json --pipeline study-head
```

Successful checks print JSON and exit with code 0, including rejections. Invalid inputs and incompatible calibration files produce a nonzero exit code.

### Choosing a policy

The default gate rejects scores below the 10th percentile of out-of-fold estimates and accepts scores at or above the median. The remaining masks go to review. Check coverage and errors on independent data before adopting these cutoffs.

The optional risk policy can defer every frame when evidence is insufficient. This happened at a 5% target on Fetal Planes. A separate 10% experiment retained 431 of 880 frames, with 34 below the proxy cutoff (7.89%). Automatic score selection underperformed the frozen score on both head datasets. Read the [assumptions and study results](benchmarks/RISK.md) before using these exploratory policies.

## Audit the gate on held-out masks

Use [the audit example](examples/audit.py) to see what a gate adds to an
existing pipeline. Record a reference Dice for each mask and replay the same
frames with the gate disabled to obtain `baseline_kept`.

```python
from usglumis import audit_gate

report = audit_gate(
    ["reject", "review", "accept", "reject"],
    [0.40, 0.91, 0.94, 0.20],
    baseline_kept=[True, True, True, False],
    failure_below=0.85,
)
print(report["reject_only"]["bad_blocked"])  # 1
print(report["accept_only"]["good_withheld"])  # 1
```

The last mask already failed a downstream check. Counting it again would
double the apparent benefit. Keep the three sequences in the same frame order.
Even baseline-excluded frames require a valid decision and observed reference
Dice. Omit frames without masks from all aligned sequences and report their
count separately. Never fill gaps with estimated scores or dummy values. Coverage uses eligible
frames as its denominator. The failure fraction uses retained frames. Empty
denominators return `None`. A Dice equal to the cutoff counts as good.

Here is a replay of the [frozen head benchmarks](benchmarks/README.md) with
all frames eligible and proxy Dice below 0.85 counted as failure.

| Test set | Policy | Retained | Failures blocked | Good masks withheld |
|---|---|---:|---:|---:|
| FP | Reject only | 783/880 | 96/378 | 1/502 |
| FP | Accept only | 184/880 | 376/378 | 320/502 |
| UCL | Reject only | 44/49 | 5/16 | 0/33 |
| UCL | Accept only | 15/49 | 16/16 | 18/33 |

Reject-only retains review candidates. Accept-only withholds them. These
frame counts describe selection, with no assumption about human corrections.
To reproduce a row, pass the corresponding local `FP_Test.jsonl` or
`UCL_Test.jsonl` cache path to `python examples/audit.py`.

## Tests

```sh
python -m pip install ".[test]"
python -m pytest -q
```

## Citation and license

If you use USGLumis in research, please cite the software using [CITATION.cff](CITATION.cff). For benchmark studies, also credit the [datasets](benchmarks/README.md#reproduce) and [reference models](benchmarks/README.md#software-reference) you use.

**Code.** The original USGLumis code is available under the [MIT License](LICENSE).

**Data and weights.** The [source and license table](benchmarks/DATA_LICENSE.md) lists each external input separately. HC18 uses CC BY 4.0, the multicentre fetal biometry deposit uses CC BY-NC-SA 4.0, and the two hip subsets have different terms. No dataset or model weights are bundled.

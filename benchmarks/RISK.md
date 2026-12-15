# Risk targets and score selection

[Reproducible example](../examples/risk.py) · [Aggregate decisions and bounds](risk_results.json) · [Original coverage curves](COMPARISON.md)

Risk here is the fraction of accepted masks with Dice below the chosen cutoff. The head reference is a proxy ellipse built from annotated diameters. An empty accepted set has undefined risk. The optional risk policy leaves the default three-tier decisions unchanged.

## Frozen four-feature score

FP supplied 398 eligible Voluson training frames in 218 groups. We sampled one frame per group for calibration. The primary 5% target did not pass the first check. At score 0.88, 1 of 74 accepted representatives was below the cutoff, with a one-sided 95% upper limit of 6.25%. The procedure stopped. The 10% and 20% runs on the same data illustrate sensitivity to the chosen target.

| Target | Last passing threshold | Calibration failures / kept | Test failures / kept, one per group | Test coverage, all 880 frames | Test failures / kept, all frames |
|---|---:|---:|---:|---:|---:|
| 5% | None | — | — | 0% | — |
| 10% | 0.86 | 4/103 | 18/237 (7.59%) | 49.0% | 34/431 (7.89%) |
| 20% | 0.84 | 18/129 | 46/301 (15.28%) | 62.5% | 91/550 (16.55%) |

UCL supplied 101 training frames in 31 filename groups. No target passed. At 0.88, zero failures in eight representatives still gave an upper limit of 31.23%. UCL group membership is provisional. The 5% result only describes this procedure and grid. For example, even with zero failures a single 95% check needs at least 59 independent accepted representatives to support 5%.

## Selection from seven frozen scores

The strictest candidate was the selection-set 60th percentile. On FP the first calibration check already included 11 failures among 73 representatives (95% upper limit 23.7%). The procedure stopped for all three targets. More selective starting points such as the 70th, 80th or 90th percentiles were untested.

After excluding Train groups linked to Test by subject or identical pixels, we sampled one representative per group (seeds 1215 for Train, 1216 for Test). A separate shuffle (1217) reserved the first third of Train groups for selection and the rest for calibration. No Test labels entered either step. The score minimizing mean risk over all top-k sizes won, averaging outcomes within ties. Candidates included the four-feature score, the three-feature fallback, compactness, foreground mean, negative entropy, flip consistency and largest-component fraction. Scores must rank higher quality first.

| Source | Selection / calibration groups | Chosen score | Test AUROC | Frozen full AUROC |
|---|---:|---|---:|---:|
| FP | 72 / 146 | Compactness | 0.907 | 0.934 |
| UCL | 10 / 21 | Flip consistency | 0.886 | 0.909 |

Both automatically selected policies deferred all frames at all three targets. As a supplementary control, we applied the same split and quantile procedure to the full score. At 10% it accepted 382 FP frames with 18 failures. The selection result was sensitive to sampling. Across 100 exploratory Train-only repetitions (representative seeds 0–99, shuffle seeds 100–199), FP chose the full score 74 times and compactness 11 times. UCL chose flip consistency 42 times and compactness 25 times. No repetition replaced the initial selection.

For the four hip patients we separately ranked frozen single features on frames from three patients and evaluated on the omitted patient. Single-class evaluation folds have no AUROC. One UltraSam training fold contained no failures. These sparse results support no hip risk claim.

## Using the optional API

1. Freeze preprocessing, weights, eligibility checks and candidate score functions. Use separate data for model fitting, selection, risk calibration and final evaluation. Keep groups disjoint across splits. The library checks unique IDs within a call. Cross-split separation is the caller's responsibility.
2. Use `select_quality` with a dictionary of named score arrays, boolean failure flags and one frame per independent group. Use the selected function unchanged on later data. A constant score ties all frames.
3. Before risk calibration fix one target, confidence, and a strictly descending list of score cutoffs. We used 0.88 down to 0.80 by 0.01 for the fixed model. Selection experiments used selection-set quantiles 60%, 50%, 40%, 30%, 20%, 10%, removing duplicates. Call `calibrate_risk` with the independent calibration scores. Record one pipeline ID including the score, model and failure definition.
4. At each cutoff, compare the one-sided exact binomial upper limit to the target. Stop at the first failed check, including zero accepted frames. Use the last passing cutoff, or review all. Call `risk_decision` only on eligible, scored masks. Preserve all upstream hard rejections. A missing score never passes. The API trusts the caller to supply the correct score and matching policy.
5. The fixed sequence limits false approval for a single prechosen target under independent, identically distributed group sampling because the first invalid cutoff in the fixed sequence must itself pass. Limits in the log are per-cutoff bounds. Searching across targets, grids, seeds or scoring models on calibration outcomes invalidates that interpretation. Representative-frame risk and pooled-frame risk can differ. Distribution shift, imperfect grouping and prior inspection of these test sets make these numbers exploratory. No clinical or cross-device guarantee follows.

Policy files include the complete prespecified threshold grid. Validation checks internal consistency, including the stopping rule, even for a missing score or a review-only policy. It cannot authenticate the calibration data or detect consistent rewrites of the entire record.

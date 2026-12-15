# How much does combining the scores help?

[All aggregate points](comparison.json) · [Data, device families and reproduction](README.md#reproduce)

We compared scores on identical masks. The model and HC18 regression were frozen. These are exploratory analyses on previously inspected test splits. They measure ranking and selection. No mask was corrected, and we did not measure time saved by reviewers.

![Failure detection AUROC for five evaluation settings](baselines.png)

## Ranking results on Fetal Planes

| Score | AUROC ↑ | Gate advantage, paired 95% interval | AURC ↓ |
|---|---:|---:|---:|
| USGLumis | 0.934 | — | 0.1392 |
| USGLumis without flip | 0.924 | +0.010 [0.003, 0.018] | 0.1433 |
| Compactness | 0.907 | +0.028 [0.011, 0.046] | 0.1578 |
| Foreground entropy | 0.900 | +0.035 [0.021, 0.049] | 0.1575 |
| Mean probability | 0.900 | +0.035 [0.021, 0.049] | 0.1564 |
| Flip consistency | 0.890 | +0.045 [0.030, 0.062] | 0.1614 |
| Peak probability | 0.714 | +0.221 [0.186, 0.256] | 0.2878 |

The FP gain over compactness is consistent across the paired bootstrap interval. On UCL, the ordering reversed (gate minus compactness −0.070, interval −0.173 to +0.012). The 49 UCL frames leave substantial uncertainty. On the hip outputs, single features matched or beat USGLumis in every model. The [hip U-Net](README.md#software-reference) and UltraSam supplied just five and two failures. Multiple raw scores ranked these perfectly in this small sample. The two-feature hip gate uses pooled out-of-fold predictions whose scales can vary across patients.

## What each score uses

- USGLumis uses entropy, compactness, largest-component fraction and flip consistency for fetal heads. The no-flip branch was fitted separately on HC18 with the other three inputs. It skips the extra segmentation pass. Hip regressions use entropy and compactness, fitted separately per model with the four patient folds described in [the protocol](README.md#final-hip-masks).
- Entropy, mean probability and ambiguity use pixels with foreground probability above 0.1. Ambiguity is the share between 0.2 and 0.8. Lower entropy or ambiguity ranks higher. Peak probability is the highest probability anywhere in the native map.
- Compactness uses the hole-filled final mask. Largest-component fraction uses the largest connected region divided by foreground area at the 0.5 threshold. Sharpness divides mean boundary gradient by mean whole-map gradient. Flip consistency compares the final mask to a horizontally flipped prediction mapped back to the original orientation. The native SAM score belongs to the selected candidate.
- Higher quality scores rank first. A failure is Dice below 0.85 against a proxy ellipse for heads or below 0.90 against a femoral-head mask for hips. AUROC gives half credit to ties. Per-method differences are USGLumis minus comparator. For heads, we resampled the same clusters for all scores (2,000 draws, seed 1214). Intervals use the 2.5th and 97.5th percentiles of two-class draws. No adjustment for multiple comparisons. UCL groups approximate subjects. Four hip patients are too few for reliable interval estimates.

## Coverage and quality

![FP failure share and absolute percentage error by fraction of frames retained](coverage.png)

For each budget, keep the highest scoring frames. Coverage means kept frames divided by all frames. Risk means the share below the Dice cutoff among those kept. We averaged outcomes within tied scores before computing cumulative means, equivalent to random ordering within ties. The JSON reports 5% steps, rounding budget counts to the nearest frame with halves rounded up. AURC is mean risk over **every** count from 1 to N. Lower is better. The random reference is the expected mean under uniform selection.

| FP retained | Frames | Low Dice among kept | Mean Dice | Mean absolute perimeter error |
|---:|---:|---:|---:|---:|
| 20% | 176 | 2 (1.14%) | 0.934 | 3.31% |
| 40% | 352 | 13 (3.69%) | 0.917 | 3.61% |
| 50% | 440 | 38 (8.64%) | 0.907 | 3.88% |
| 60% | 528 | 80 (15.15%) | 0.897 | 4.03% |
| 80% | 704 | 207 (29.40%) | 0.877 | 4.44% |
| 100% | 880 | 378 (42.95%) | 0.832 | 6.28% |

At 40% coverage, compactness retained 27 failures, entropy 30 and flip consistency 27. The full gate retained 13. At 20%, entropy retained zero failures and USGLumis retained two. At 80%, compactness and USGLumis were within two failures of each other. The 40% example illustrates one trade-off. We have no evidence for a universal optimum.

## Can a threshold selected in advance reproduce a budget?

A fixed top-k analysis requires a complete batch. We also set score cutoffs using only the score distribution of same-family Train images, without fitting to their Dice labels. We excluded Train frames with Test subject IDs (filename prefixes for UCL) or Test pixel hashes. Each threshold is the quantile at one minus the target fraction. We kept all Test scores at or above the cutoff. These exploratory operating points leave the original three-tier policy unchanged.

| Source | Target on Train | Cutoff | Actual Test coverage | Low Dice among kept |
|---|---:|---:|---:|---:|
| FP, 398 Train | 20% | 0.9120 | 170/880 (19.3%) | 2/170 |
| FP | 40% | 0.8696 | 364/880 (41.4%) | 16/364 |
| FP | 50% | 0.8570 | 454/880 (51.6%) | 43/454 |
| UCL, 101 Train | 20% | 0.8769 | 21/49 (42.9%) | 1/21 |
| UCL | 40% | 0.8379 | 28/49 (57.1%) | 2/28 |
| UCL | 50% | 0.8181 | 36/49 (73.5%) | 6/36 |

Even a same-family threshold can miss its coverage target. The device labels identify a family, with no evidence for specific scanner models. The proxy ellipse comes from annotated diameters. This comparison cannot establish measurement safety or clinical benefit.

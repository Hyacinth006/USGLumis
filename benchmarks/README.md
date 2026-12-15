# External head images and final hip masks

[Baseline comparisons and coverage](COMPARISON.md) · [Aggregate measurements](results.json) · [Hip scan quality check](scan_check.json) · [Reproduction commands](#reproduce) · [Data and model licenses](DATA_LICENSE.md)

## Frozen head calibration

![Low Dice fraction by decision tier](tiers.png)

We applied the [fetal head U-Net](#software-reference) and its HC18 calibration unchanged to the official Head_Test partitions in MultiCentre-Fetal-Biometry-2025. Fetal Planes (FP) and UCL are fetal head sources. These findings do not establish performance in pediatric abdominal ultrasound. The combined MULTICENTRE directory repeats the source datasets and was excluded.

| Test set | Frames | Below cutoff | Spearman ρ | Failure AUROC (95% interval) | Mean absolute score error |
|---|---:|---:|---:|---:|---:|
| FP, GE Voluson family | 880 | 378 | 0.899 | 0.934 (0.918–0.951) | 0.042 |
| UCL, GE Voluson family | 49 | 16 | 0.804 | 0.909 (0.800–0.985) | 0.046 |

A failure here means Dice below 0.85 against a **proxy**. The archive supplies four diameter endpoints, with no manual pixel masks. We place the ellipse center at the mean of the four endpoints, use the two measured diameters as axis lengths and take orientation from the occipitofrontal axis. We rasterize that ellipse at original resolution. Circumference error is the absolute percentage difference from its perimeter in pixels. Lower predicted scores indicate higher failure risk. Area under the ROC curve measures ranking across cutoffs.

| Set | Retention policy | Kept | Below cutoff among kept | Mean Dice | Mean absolute circumference error |
|---|---|---:|---:|---:|---:|
| FP | All | 880 | 378 | 0.832 | 6.28% |
| FP | A · accept + review | 783 | 282 | 0.864 | 4.78% |
| FP | B · accept only | 184 | 2 | 0.933 | 3.38% |
| UCL | All | 49 | 16 | 0.848 | 5.48% |
| UCL | A · accept + review | 44 | 11 | 0.883 | 4.45% |
| UCL | B · accept only | 15 | 0 | 0.929 | 2.59% |

Selection changes the evaluated subset. USGLumis never modifies the segmentation. A rejects scores below 0.769. B also withholds scores below 0.907. These cutoffs were the HC18 grouped out-of-fold 10th and 50th percentiles. A rejected 96 of 378 low-Dice FP masks and 1 of 502 higher-Dice masks. It left 599 cases marked for review. B retained only 20.9% of FP frames. The UCL accept tier contains only 15 frames. Only 35 of 49 UCL test frames have a pixel-to-mm rate, so the headline comparison uses relative errors.

### Device labels, duplicates and sensitivity

- Device families follow README-FP.md and README-UCL.md inside archive 30819911. FP uses AlokaFit for Aloka Prosound and a blank Algo for GE Voluson. UCL reports GE Voluson at source level. The CSV files do not identify specific scanner versions. All 358 Aloka frames are in FP Train. Their exploratory frozen-score AUROC was 0.956, yet 326/358 masks fell below the proxy cutoff and only 2/358 were accepted. Different preprocessing and populations confound any scanner comparison.
- The two external sources and the original HC18 inputs had no cross-source exact grayscale pixel matches. This check cannot rule out transformed copies. The 880 FP test records have 849 distinct decoded images. Keeping the first record per hash gives AUROC 0.936. Removing every repeated image gives 0.937 on 820 frames. Excluding 17 FP test images with endpoints outside the image gives 0.934. UCL has 49 distinct test images.
- Intervals are exploratory 2,000-draw percentile bootstraps with seed 1214, resampling groups and retaining all their frames. FP has 460 SubjectIDs, merged to 458 clusters by links through identical pixels. UCL has empty subject fields. The 16 filename-prefix groups are a sensitivity approximation, not verified patient IDs.
- HC18 originally supplied 999 frames. The old segmentation script used 701 training and 78 validation frames with the standard filename suffix. USGLumis used all 999, grouping by rounded reference circumference. The internal fit has training overlap. All cross-source checks use the frozen four-feature branch with flip consistency.

### Within-dataset recalibration by scanner family

We refit only the quality model using each source's Train partition. We excluded one FP calibration image matching test pixels and nine UCL records sharing seven filename prefixes with Test. This leaves 756 FP and 101 UCL calibration images. The UCL split cannot be independently verified at patient level.

| Source | Reject / pass | Failure AUROC | A kept · below | B kept · below |
|---|---|---:|---:|---:|
| FP mixed (358 Aloka + 398 Voluson) | 0.568 / 0.767 | 0.929 | 849 · 347 | 667 · 178 |
| FP Voluson only (398) | 0.747 / 0.846 | 0.927 | 787 · 287 | 458 · 50 |
| UCL | 0.738 / 0.820 | 0.938 | 45 · 12 | 35 · 5 |

Both FP fits were evaluated on the same 880 Voluson frames. At the median cutoff, the low-Dice share among accepted masks fell from 178/667 (26.7%) to 50/458 (10.9%) as coverage fell from 75.8% to 52.0%. The mixed fit includes 326 failures in 358 Aloka frames. Scanner composition, calibration size, fitted coefficients and cutoffs changed together. This comparison cannot isolate a scanner effect or establish within-family threshold instability.

Hard rejections count toward the reject tier and total frames. Score-based correlations, error and AUROC exclude them. There were none in either head test set.

Three anomalously small FP training reference ellipses had perimeters under 100 pixels and distorted mean training percentage errors. Removing them in a secondary mixed FP refit changed test AUROC from 0.92945 to 0.92927. No test labels were edited. We retain the original training results in the JSON.

## Final hip masks

We evaluated the same 55 frames from four patients held out by the [hip U-Net](#software-reference). Its predicted box, padded by six pixels, prompted both ViT-B checkpoints. Neither prompt nor candidate choice used a reference mask. We chose the candidate with the highest native score and used its own full-resolution logits and binary output. The reference is the green femoral-head label, resized with nearest-neighbor interpolation. Failure means Dice below 0.90.

We fitted separate two-feature regressions with entropy and compactness. For each outer fold one patient was held out. The other three patients provided inner grouped predictions for selecting regularization and thresholds. The reported scores pool all four outer folds. These are exploratory results from a small, previously studied cohort. The SAM comparison uses a common multimask protocol, with no claim about other inference recipes.

| Final output | Mean Dice | Failures | Gate AUROC | Native AUROC | A kept · failures | B kept · failures |
|---|---:|---:|---:|---:|---:|---:|
| Hip U-Net | 0.944 | 5 | 0.876 | — | 51 · 1 | 35 · 0 |
| UltraSam | 0.950 | 2 | 0.925 | 0.991 | 51 · 0 | 24 · 0 |
| MedSAM | 0.884 | 34 | 0.861 | 0.690 | 50 · 29 | 34 · 14 |

Both UltraSam failures came from one patient. Its native score ranked failures better. MedSAM had 29 low-Dice results on frames where the upstream mask met the cutoff. Applying the upstream regression unchanged to the two models' final features retained only 13 UltraSam and zero MedSAM frames under A. Pipeline-specific calibration matters. The adapter in [sam_gate.py](sam_gate.py) takes the first two outputs of SamPredictor.predict with return_logits enabled. A second inference run matched all 110 masks by digest, all decisions and all scores to within 1e-10. The final-mask adapter is experimental.

### External hip check

The Hong Kong Polytechnic subset provides scan-quality categories, with no matching femoral-head masks here. Fitting on the 55 hip U-Net predictions and transferring to this subset rejected **all 51 images**, including all 26 marked Good Quality. The 25 substandard images and 26 standard images address scan suitability, a different endpoint. This result rules out recommending these thresholds for that source.

## Reproduce

Use Python 3.9 with usglumis installed locally. The benchmark also used the [reference segmentation package](#software-reference), Torch 2.8.0, segment-anything 1.0, Pillow 10.4.0, opencv-python 4.10.0.84, NumPy 2.0.2, SciPy 1.13.1 and Matplotlib 3.9.4. Run from the repository root with the relevant local paths substituted. The quoted shell variables refer to user-supplied files. Keep caches outside version control. Obtain each dataset and model separately and check its terms of use. This repository contains only code, documentation, aggregate statistics and plots.

- Original [HC18](https://zenodo.org/records/1322001) training PNGs, annotations and pixel-size CSV, plus the [cited head and hip weights](#software-reference).
- [Multicentre fetal biometry](https://doi.org/10.5522/04/30819911) archive 30819911.zip or its nested MultiCentre-Fetal-Biometry-2025.zip. See the [dataset paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC13237054/) for annotation details. Use the FP and UCL images and CSVs from this same archive.
- [Open Hip Dysplasia](https://doi.org/10.5281/zenodo.16785185) Radiopaedia and Hong Kong Polytechnic data directories. The frozen split is given by zero-based positions 1, 5, 9 and 10 among 14 lexicographically sorted IDs with paired labels.
- [SAM](https://github.com/facebookresearch/segment-anything)-format [UltraSam](https://github.com/Bumble-B127/UltraSam) and [MedSAM](https://github.com/bowang-lab/MedSAM) ViT-B weights. [Conversion code](convert_ultrasam.py) accepts a tensor-only UltraSam state dictionary. The original training bundle may include unsupported metadata. This run used the preconverted checkpoint. No raw data or weights are included.

```sh
python benchmarks/input_hashes.py --hc18 "$HC18" --hip "$HIP_DATA" --hk "$HK_DATA" | diff - benchmarks/trees.sha256
python benchmarks/calibrate_head.py --data "$HC18" --csv "$HC_CSV" --head "$HEAD" --out benchmarks/cache
python benchmarks/head.py --archive "$ARCHIVE" --head "$HEAD" --calibrator benchmarks/cache/head_local.json --out benchmarks/cache
python benchmarks/hip.py --data "$HIP_DATA" --hip "$HIP" --ultrasam "$ULTRA" --medsam "$MED" --out benchmarks/cache
python benchmarks/hip.py --data "$HIP_DATA" --hip "$HIP" --ultrasam "$ULTRA" --medsam "$MED" --out benchmarks/cache --verify
python benchmarks/analyze.py benchmarks/cache benchmarks/results.json
python benchmarks/scan_check.py --data "$HK_DATA" --hip "$HIP" --cache benchmarks/cache --out benchmarks/scan_check.json
python benchmarks/plot.py
python benchmarks/compare.py benchmarks/cache benchmarks/comparison.json
python benchmarks/plot_compare.py
python benchmarks/risk_study.py benchmarks/cache benchmarks/risk_results.json
```

The head and hip analyses can also be run separately with `--which head` or `--which hip` and a different output filename. Individual files are listed in [checksums](inputs.sha256). The original hip archive was unavailable. [Directory digests](trees.sha256) cover the extracted inputs instead. The script hashes UTF-8 lines of the form `sha256  basename`, sorted by case-sensitive basename in Unicode code point order, with a trailing LF per file (top-level PNG files for HC18, PNG and JSON for hip and HK).

The comparison requires both tasks. Regenerate head and hip caches if they predate the max_prob field. To redraw the two comparison figures from aggregate results alone, run `python benchmarks/plot_compare.py` with Matplotlib installed.

## Software reference

He, J. (2026). [*POCUSKit: 117K-parameter task heads for point-of-care ultrasound*](https://github.com/Hyacinth006/pocuskit/tree/b99356a) (version 0.1.0, commit `b99356a`) [Computer software]. GitHub.

The [checkpoint license notice](https://github.com/Hyacinth006/pocuskit/blob/b99356a/DATA_LICENSE.md) gives separate terms for each weight.

The [benchmark adapter](reference_models.py) uses this package for inference with `head_ellipse.pt` and `hip_box.pt`, mask restoration and circumference measurement. Install the cited revision only to regenerate predictions from images. USGLumis calibration, scoring, examples and aggregate plots run independently of it. Please cite the original software when using these reference models.

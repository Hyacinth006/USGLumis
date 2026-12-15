# Benchmark sources and licenses

The [MIT license](../LICENSE) covers the original USGLumis code. It grants no rights to external images, annotations, model weights or third-party software. The Python wheel contains the library and its package metadata. The source repository also includes synthetic examples, analysis scripts, aggregate statistics and plots. It distributes no patient images, per-frame predictions, fitted calibrators or model weights.

## Images and annotations

| Input used in the benchmark | Source and attribution | Terms for that input |
|---|---|---|
| HC18 training images, annotations and circumference CSV | T. L. A. van den Heuvel et al., [Automated measurement of fetal head circumference](https://zenodo.org/records/1322001), version 1. We fitted ellipses to the annotations and used 999 frames for local calibration. | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| Fetal Planes and UCL head splits, including landmark coordinates | C. Di Vece et al., [Multicentre fetal biometry dataset](https://doi.org/10.5522/04/30819911), archive `30819911.zip`. We reconstructed proxy ellipses from diameter endpoints. Both splits came from this deposit. | [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) per the [dataset record](https://api.datacite.org/dois/10.5522/04/30819911). The [article](https://doi.org/10.1038/s41598-026-47854-3) has its own license. |
| Radiopaedia hip images and femoral-head labels | [Open Hip Dysplasia, Radiopaedia subset](https://github.com/radoss-org/open-hip-dysplasia/blob/main/radiopedia_ultrasound_2d/README.md). We resized labels for a 55-frame evaluation. The source README maps each case to its contributor and citation. Retain the relevant case credits when reusing images. | [CC BY-NC-SA 3.0 Unported](https://creativecommons.org/licenses/by-nc-sa/3.0/) |
| Hong Kong Polytechnic University hip images and scan-quality labels | [Open Hip Dysplasia, Hong Kong subset](https://github.com/radoss-org/open-hip-dysplasia/blob/main/hong_kong_poly_ultrasound_2d/README.md), from R. Liu et al., [NHBS-Net](https://doi.org/10.1109/TMI.2021.3087857). We used 51 frames for a scan-quality check only. | [Apache 2.0](https://www.apache.org/licenses/LICENSE-2.0) per the subset README and [original project](https://github.com/hidden-ops/NHBS-Net_SPJ_dataset) |

The [Open Hip Dysplasia V2.0 deposit](https://doi.org/10.5281/zenodo.16785185) lists multiple licenses. The two extracted ultrasound folders each include a README specifying their respective terms. The benchmark uses neither the X-ray collections nor their license for these ultrasound images.

The multicentre archive's general README refers to a LICENSE file that was absent from the copy inspected. The table uses the license registered for the dataset DOI. It covers the benchmark input as obtained from that deposit. Check the terms for any separately acquired source images.

## Model weights and software

| Input | Evidence and terms |
|---|---|
| `head_ellipse.pt` | [Reference U-Net release and checkpoint notice](README.md#software-reference). The publisher assigns [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) to the head checkpoint. |
| `hip_box.pt` | The [same release](README.md#software-reference) assigns [CC BY-NC-SA 3.0](https://creativecommons.org/licenses/by-nc-sa/3.0/) to the hip checkpoint. Its inference code is MIT-licensed. |
| `medsam_vitb.pth` | The local file matches the published MD5 of `medsam_vit_b.pth` in the [MedSAM weights deposit](https://zenodo.org/records/10689643), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The [MedSAM code](https://github.com/bowang-lab/MedSAM) is Apache 2.0. |
| `ultrasam_faithful.pth` | The [UltraSam repository](https://github.com/Bumble-B127/UltraSam) declares [CC BY-NC-SA 4.0](https://github.com/Bumble-B127/UltraSam/blob/main/LICENSE). We evaluated a locally converted checkpoint. Its individual redistribution terms and conversion history remain unverified. Obtain the original weights from the authors and confirm terms before reuse. |
| SAM inference library | [Segment Anything](https://github.com/facebookresearch/segment-anything) uses [Apache 2.0](https://github.com/facebookresearch/segment-anything/blob/main/LICENSE). Loading another model through this library does not change that model's terms. |

## Reuse and verification

Credit the creators, preserve applicable notices, link the licenses and identify changes. For NC-SA materials, use is restricted to noncommercial purposes under those licenses and shared adaptations carry share-alike obligations. Follow the applicable license text for redistribution. A checksum verifies file identity only.

See the [reproduction instructions](README.md#reproduce), [file hashes](inputs.sha256) and [extracted directory hashes](trees.sha256). The original hip archive was unavailable. The local HC18 CSV and MedSAM checkpoint matched their respective Zenodo file checksums.

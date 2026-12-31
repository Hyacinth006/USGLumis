# Changelog

## 0.2.0 (2026-12-31)

- Add `audit_gate` for labelled, paired gate evaluations. Compare the baseline,
  reject-only and accept-only policies on the same eligible frames.
- Exclude candidates already withheld by a downstream check from the gate's
  incremental counts. Report undefined fractions as JSON null.
- Keep existing scoring, calibration and risk thresholds unchanged.

## 0.1.0

Initial release with mask features, quality calibration, assessment and risk policies.

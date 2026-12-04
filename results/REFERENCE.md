# Reference results

Expected numbers for confirming a successful reproduction. All values use the reported
setting: **per-source normalization**, seed 42, leave-one-source-out (LOSO) cross-validation
over the three training sources (basketball, pokemon, weather) with **recipes** held out as
the test source. Small deviations (±0.01–0.02) are expected across hardware/library versions;
the ablation drops are single-seed and noisy below ~0.02.

Chance baselines: 7-class acc ≈ 0.143; 3-class majority (Local) acc ≈ 0.441.

## Table 1 — Atomic task classification

LOSO cross-validation (mean ± fold std):

| Model | Scheme | Acc | F1-macro | κ |
|---|---|---|---|---|
| XGBoost (summary) | 7-class | 0.536 ± 0.020 | 0.535 ± 0.017 | 0.459 |
| BiGRU (temporal)  | 7-class | 0.550 ± 0.007 | 0.548 ± 0.010 | 0.475 |
| XGBoost (summary) | 3-class | 0.683 ± 0.006 | 0.665 ± 0.005 | 0.510 |
| BiGRU (temporal)  | 3-class | 0.666 ± 0.009 | 0.657 ± 0.009 | 0.491 |

Held-out test (recipes):

| Model | Scheme | Acc | F1-macro | κ |
|---|---|---|---|---|
| XGBoost | 7-class | 0.638 | 0.641 | 0.577 |
| BiGRU   | 7-class | 0.569 | 0.574 | 0.497 |
| XGBoost | 3-class | 0.713 | 0.703 | 0.556 |
| BiGRU   | 3-class | 0.724 | 0.713 | 0.579 |

## Table 1 — Online multi-task classification (UniGRU-CRF)

Metrics: Seg = segment-F1 (primary), TS = timestep-F1, Bnd = boundary-F1 (±3 steps).

| Stitching | Scheme | Split | Seg | TS | Bnd |
|---|---|---|---|---|---|
| Log-level (Variant A)     | 7-class | CV   | 0.399 ± 0.023 | 0.378 | 0.172 |
| Feature-level (Variant B) | 7-class | CV   | 0.353 ± 0.019 | 0.338 | 0.394 |
| Log-level (Variant A)     | 7-class | Test | 0.445 | 0.426 | 0.150 |
| Feature-level (Variant B) | 7-class | Test | 0.325 | 0.288 | 0.401 |
| Log-level (Variant A)     | 3-class | CV   | 0.542 ± 0.024 | 0.528 | 0.125 |
| Feature-level (Variant B) | 3-class | CV   | 0.562 ± 0.011 | 0.529 | 0.323 |
| Log-level (Variant A)     | 3-class | Test | 0.511 | 0.500 | 0.105 |
| Feature-level (Variant B) | 3-class | Test | 0.497 | 0.433 | 0.302 |

## Table 2 — Feature ablations (LOSO, ΔF1-macro vs. full model)

Full-model F1-macro — XGBoost: 0.535 (7-class) / 0.665 (3-class);
BiGRU: 0.548 (7-class) / 0.657 (3-class).

BiGRU (temporal features):

| Configuration | #f | Δ 7-class | Δ 3-class |
|---|---|---|---|
| − stateless               | 16 | −0.025 | −0.009 |
| − stateful                |  8 | −0.064 | −0.068 |
| − point-level             |  9 | +0.029 | +0.004 |
| − step-level              | 10 | −0.093 | −0.028 |
| − anchor-relative         |  1 | +0.009 | −0.012 |
| − running statistics      |  4 | −0.013 | −0.013 |
| shuffled timestep order (H4) | – | −0.047 | −0.018 |

XGBoost (summary features), drop one feature group:

| Dropped group | #f | Δ 7-class | Δ 3-class |
|---|---|---|---|
| aggregated statistics | 22 | −0.050 | −0.026 |
| distributional        |  5 | −0.006 | −0.023 |
| rates                 |  3 | +0.006 | +0.003 |
| cumulative            |  2 | +0.000 | −0.015 |
| whole-sequence        |  7 | −0.033 | −0.013 |

Reproduce with: `make table1` (both tables' classification rows) and `make table2` (ablations).

# Latest Event Results

## Deploy track

- task: **Mobility Transition Presence**
- labels: `[24, 26, 27]` (Walking, Standing Up, Lying Down)
- target: `sample_presence` F1 under `FP/hour <= 10`
- split: by participant (val `3, 9, 10`, test `6, 11, 15`, all others train)
- normalization: global (train-split mean/std per channel, saved in the checkpoint)
- thresholds: chosen on val, then test is read once

## Main result: leave-one-participant-out over 16 people

Run `runs/20261211_214103_6906b8a9` (`scripts/evaluate_all_participants.py`). Table in `docs/results.md`.
Best: gradient boosting, full features, `earbuds_glasses`: pooled F1 0.898, per person 0.899 ± 0.030, FP/hour 6.6, 14/16 people within 10/hour.

## Runs (11 December 2026, global normalization)

| Step | `tcn_layers=1` | `tcn_layers=2` |
|---|---|---|
| train | `runs/20261211_194448_5617401f` | `runs/20261211_194854_d27734be` |
| calibrate (val) | `runs/20261211_195238_9e073ccb` | `runs/20261211_200533_9e073ccb` |
| eval `earbuds_glasses` (test) | `runs/20261211_195543_35b5e168` | `runs/20261211_200545_7fc7630d` |
| eval `glasses_only` (test) | `runs/20261211_195616_cd3d8614` | `runs/20261211_200554_8d8aa38c` |

Baselines: `runs/20261211_195653_255fbafe`.
Benchmarks (`tcn_layers=1`): `runs/20261211_200651_4355caaa`, `runs/20261211_200655_4355caaa` (model only), `runs/20261211_200653_4355caaa`, `runs/20261211_200657_4355caaa` (end to end).

Training loss per epoch:

- `tcn_layers=1`: 0.1449, 0.1386, 0.1360
- `tcn_layers=2`: 0.1374, 0.1289, 0.1215

## Val operating points (`FP/hour <= 10`)

| `tcn_layers` | Profile | Threshold | F1 | Precision | Recall | FP/hour |
|---|---|---:|---:|---:|---:|---:|
| 1 | `earbuds_glasses` | 0.68 | 0.7559 | 0.8482 | 0.6817 | 9.12 |
| 1 | `glasses_only` | 0.72 | 0.7339 | 0.8446 | 0.6488 | 8.92 |
| 2 | `earbuds_glasses` | 0.74 | 0.7001 | 0.8234 | 0.6090 | 9.76 |
| 2 | `glasses_only` | 0.795 | 0.8028 | 0.8590 | 0.7535 | 9.25 |

## Test at the val thresholds

| `tcn_layers` | Profile | F1 | Precision | Recall | FP/hour | TP / FP / FN |
|---|---|---:|---:|---:|---:|---|
| 1 | `earbuds_glasses` | 0.7034 | 0.8159 | 0.6182 | 10.47 | 727 / 164 / 449 |
| 1 | `glasses_only` | 0.5545 | 0.8605 | 0.4090 | 4.98 | 481 / 78 / 695 |
| 2 | `earbuds_glasses` | 0.4883 | 0.7799 | 0.3554 | 7.54 | 418 / 118 / 758 |
| 2 | `glasses_only` | 0.5251 | 0.8621 | 0.3776 | 4.53 | 444 / 71 / 732 |

Motion-std baseline on test: F1 0.7619, precision 0.8447, recall 0.6939, FP/hour 9.58.

## Feature models (run `runs/20261211_203447_4355caaa`)

| Model | Profile | Val threshold | Test F1 | Precision | Recall | FP/hour | Test AUC |
|---|---|---:|---:|---:|---:|---:|---:|
| Logistic regression | `earbuds_glasses` | 0.371 | 0.8742 | 0.8463 | 0.9039 | 12.33 | 0.901 |
| Gradient boosting | `earbuds_glasses` | 0.334 | 0.8934 | 0.8310 | 0.9660 | 14.75 | 0.933 |
| Logistic regression | `glasses_only` | 0.439 | 0.8738 | 0.8307 | 0.9218 | 14.11 | 0.885 |
| Gradient boosting | `glasses_only` | 0.510 | 0.8913 | 0.8642 | 0.9201 | 10.86 | 0.920 |

## Window length (`tcn_layers=1`, `earbuds_glasses`, threshold from val)

| Window | Val F1 | Test F1 | Test FP/hour | Train | Calibrate | Eval |
|---|---:|---:|---:|---|---|---|
| 1.0 s | 0.7458 | 0.7143 | 9.96 | `20261211_211013_33cfc037` | `20261211_211407_89bc679f` | `20261211_211416_c9659083` |
| 1.5 s | 0.7559 | 0.7034 | 10.47 | `20261211_194448_5617401f` | `20261211_195238_9e073ccb` | `20261211_195543_35b5e168` |
| 3.0 s | 0.8301 | 0.7682 | 10.41 | `20261211_210008_fa1fbba6` | `20261211_210444_1ad45232` | `20261211_210453_84fa93dd` |
| 5.0 s (default) | 0.8563 | 0.8225 | 10.47 | `20261211_210458_067b6077` | `20261211_212016_101a756a` | `20261211_212025_a6707d0d` |
| 8.0 s | 0.9011 | 0.8201 | 10.98 | `20261211_211422_c0f17dee` | `20261211_211937_b35f9593` | `20261211_211946_44fe511b` |

5 s `glasses_only`: threshold 0.735, val F1 0.7369, test F1 0.6006, precision 0.8259, recall 0.4719, FP/hour 7.47 (`20261211_212032_9839504a`).

## Compact feature set (run `runs/20261211_204531_4355caaa`, 9 named features per device)

| Model | Profile | Val F1 | Test F1 | Precision | Recall | FP/hour | Test AUC |
|---|---|---:|---:|---:|---:|---:|---:|
| Logistic regression | `earbuds_glasses` | 0.8825 | 0.8778 | 0.8450 | 0.9133 | 12.58 | 0.892 |
| Gradient boosting | `earbuds_glasses` | 0.8911 | 0.8831 | 0.8370 | 0.9345 | 13.67 | 0.905 |
| Logistic regression | `glasses_only` | 0.8204 | 0.8401 | 0.8000 | 0.8844 | 16.60 | 0.829 |
| Gradient boosting | `glasses_only` | 0.8431 | 0.8131 | 0.8050 | 0.8214 | 14.94 | 0.821 |

## Leave-one-participant-out thresholds (13 dev people, test read once)

Runs: compact `runs/20261211_205356_4355caaa`, full `runs/20261211_205504_4355caaa`.

| Method | Features | Profile | Budget used | Threshold | Test F1 | Precision | Recall | Test FP/hour |
|---|---|---|---:|---:|---:|---:|---:|---:|
| Motion std | 1 | any | 10 | 19.774 | 0.7846 | 0.8175 | 0.7543 | 12.65 |
| Motion std | 1 | any | 7 | 21.218 | 0.7421 | 0.8464 | 0.6607 | 9.00 |
| Gradient boosting | compact | `earbuds_glasses` | 10 | 0.541 | 0.8841 | 0.8553 | 0.9150 | 11.62 |
| Gradient boosting | compact | `earbuds_glasses` | 7 | 0.720 | 0.8588 | 0.8987 | 0.8223 | 6.96 |
| Logistic regression | compact | `earbuds_glasses` | 7 | 0.660 | 0.8449 | 0.8824 | 0.8104 | 8.11 |
| Gradient boosting | full | `earbuds_glasses` | 10 | 0.456 | 0.8957 | 0.8480 | 0.9490 | 12.77 |
| Gradient boosting | full | `earbuds_glasses` | 7 | 0.622 | 0.8946 | 0.8806 | 0.9090 | 9.26 |
| Logistic regression | full | `earbuds_glasses` | 7 | 0.608 | 0.8443 | 0.8772 | 0.8138 | 8.56 |
| Gradient boosting | compact | `glasses_only` | 7 | 0.780 | 0.7499 | 0.8445 | 0.6743 | 9.32 |
| Logistic regression | compact | `glasses_only` | 7 | 0.758 | 0.7977 | 0.8166 | 0.7798 | 13.16 |
| Gradient boosting | full | `glasses_only` | 7 | 0.656 | 0.8818 | 0.8818 | 0.8818 | 8.88 |
| Logistic regression | full | `glasses_only` | 7 | 0.662 | 0.8363 | 0.8689 | 0.8061 | 9.13 |

## Superseded runs (10 December 2026, per-sample normalization)

Those runs used per-sample normalization and a second per-window normalization in training only.
Best test F1 was 0.4864 (`tcn_layers=2`, `earbuds_glasses`), with sample AUC near 0.5.
They are kept in `runs/` for reference but are no longer the reported results.

## Earlier numbers (withdrawn)

The February 2026 ledger reported F1 0.6117 at threshold 0.835 for `earbuds_glasses`.
That evaluation used `test_data.h5`, which was a link to `train_data.h5`.
The threshold grid also included the value that was then reported.
Those numbers are training-set numbers and are withdrawn.

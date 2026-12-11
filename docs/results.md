# Results in Detail

This page holds all result tables. The README shows only the main ones.
Run ids point to folders under `runs/`; the run ledger is `docs/event/results_latest.md`.

## Leave-one-participant-out over all 16 people (main result)

The fixed split was read many times during development, so the main result does not rely on it.
Here every person is held out once. The other 15 people choose the threshold (participant-grouped 5-fold CV, budget 7 per hour as a safety margin) and train the model. The held-out person is scored once.
Run: `runs/20261211_214103_6906b8a9` (`scripts/evaluate_all_participants.py`).

| Profile | Method | Features | F1, pooled (%) | F1 per person, mean ± std (%) | Precision (%) | Recall (%) | FP/hour, pooled | FP/hour per person (min–max) | People within 10/hour |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| `earbuds_glasses` | Motion std | 1 | 66.7 | 66.1 ± 9.8 | 85.5 | 54.6 | 7.0 | 2.2–15.7 | 13/16 |
| `earbuds_glasses` | Logistic regression | compact (18) | 83.5 | 83.4 ± 4.6 | 89.6 | 78.1 | 6.8 | 0.8–18.8 | 13/16 |
| `earbuds_glasses` | Gradient boosting | compact (18) | 84.7 | 84.7 ± 3.6 | 89.8 | 80.1 | 6.8 | 0.9–21.3 | 13/16 |
| `earbuds_glasses` | Logistic regression | full (60) | 85.6 | 85.4 ± 6.0 | 90.1 | 81.5 | 6.7 | 1.5–16.3 | 13/16 |
| `earbuds_glasses` | **Gradient boosting** | **full (60)** | **89.8** | **89.9 ± 3.0** | **91.0** | **88.6** | **6.6** | 1.1–18.3 | **14/16** |
| `glasses_only` | Logistic regression | compact (9) | 69.7 | 68.6 ± 8.3 | 86.4 | 58.5 | 7.0 | 2.0–19.8 | 11/16 |
| `glasses_only` | Gradient boosting | compact (9) | 73.3 | 72.8 ± 6.8 | 87.5 | 63.1 | 6.8 | 0.7–19.3 | 13/16 |
| `glasses_only` | Logistic regression | full (30) | 83.2 | 83.0 ± 7.0 | 89.7 | 77.5 | 6.7 | 1.2–15.4 | 14/16 |
| `glasses_only` | **Gradient boosting** | **full (30)** | **87.7** | **87.8 ± 3.4** | **90.3** | **85.3** | **6.9** | 2.2–19.3 | **14/16** |

Motion std only uses the glasses gyro, so it is the same for both profiles.
`TinyTCN` is not in this table: training it 16 times was too slow for this round.

## Methods at a glance

Every method answers the same question: "Is the person walking, standing up or lying down in this 30 s sample?"
The numbers are on the test participants, `earbuds_glasses` profile, with the threshold chosen on val.

| Method | What it sees (input) | Size | How it decides | Test F1 (%) | Test AUC |
|---|---|---|---|---:|---:|
| Always positive | nothing | 0 | always says yes | 76.99 (44.9 FP/h) | – |
| Energy only | 1.5 s candidate windows, glasses channels 3–5 (run before the window change) | 0 | peak motion energy in any window ≥ threshold | 49.75 | – |
| Motion std | whole 30 s, raw glasses channels 3–5 | 1 number | std over 30 s ≥ threshold | 76.21 | 0.807 |
| `TinyTCN` (1 layer) | 5 s candidate windows (about 341 frames × 12 channels: 6 glasses + 6 earbuds), global normalization | 386 params | score per frame → max in window → max over windows | 82.25 | 0.814 |
| Logistic regression, compact | whole 30 s, raw signal → 9 named features per device (18) | 19 weights | weighted sum → probability ≥ threshold | 87.78 | 0.892 |
| Gradient boosting, compact | same 18 features | 200 small trees | tree votes → probability ≥ threshold | 88.31 | 0.905 |
| Gradient boosting, full | whole 30 s, raw signal → 30 features per device (60) | 200 small trees | same | 89.34 | 0.933 |

Why the window is 5 s: the target events last 5–8 s in the train labels (median 5 s for Walking, Standing Up and Lying Down).
The old 1.5 s window (`window_len_s: 1.50`, a design choice from February 2026) saw only a small part of an event.
A sweep of the window length for `TinyTCN` (1 layer, `earbuds_glasses`, threshold from val):

| Window | Val F1 (%) | Test F1 (%) | Test FP/hour | Train run |
|---|---:|---:|---:|---|
| 1.0 s | 74.58 | 71.43 | 9.96 | `runs/20261211_211013_33cfc037` |
| 1.5 s (old) | 75.59 | 70.34 | 10.47 | `runs/20261211_194448_5617401f` |
| 3.0 s | 83.01 | 76.82 | 10.41 | `runs/20261211_210008_fa1fbba6` |
| **5.0 s (default)** | **85.63** | **82.25** | 10.47 | `runs/20261211_210458_067b6077` |
| 8.0 s | 90.11 | 82.01 | 10.98 | `runs/20261211_211422_c0f17dee` |

Longer windows help a lot.
8 s scores higher than 5 s on val. 5 s was kept because it matches the median event length, and a shorter window gives a faster decision on a device.
This choice was not based on test.

The 9 compact features per device (`src/xrfv2_mobility/event/features.py`, `compact_features`):

| Feature | Meaning |
|---|---|
| `gyro_std` | how much it turns: std of the gyroscope magnitude |
| `gyro_jerk` | how sharp the movement is: mean frame-to-frame change of the gyroscope magnitude |
| `acc_gait` | walking rhythm: share of accelerometer power at 0.5–3 Hz |
| `acc_shift` | posture change: accelerometer mean at the end minus at the start |
| `acc_mean_x`, `acc_mean_y`, `acc_mean_z` | glasses: where gravity points, so how the head is held. AirPods: mean of user acceleration (gravity removed) |
| `acc_level`, `gyro_level` | mean accelerometer and gyroscope magnitude |

Channels: for both devices, channels 0–2 are the accelerometer and 3–5 the gyroscope.
This was checked against the official XRF V2 loader and the data (see `docs/dataset_xrfv2.md`).

## Results on the fixed split

These results use the fixed participant split (train 10 people, val 3, test 3). All models were trained on the train participants with seed 42 and global normalization.
Thresholds were chosen on val under `FP/hour <= 10`.
Test was used once per row, at that row's val threshold.

### `TinyTCN` on test (`sample_presence`)

| `tcn_layers` | Window | Profile | Val threshold | F1 (%) | Precision (%) | Recall (%) | FP/hour | Budget met on test | Eval run |
|---|---|---|---:|---:|---:|---:|---:|---|---|
| **1 (386 params)** | **5 s** | `earbuds_glasses` | 0.73 | **82.25** | 85.09 | 79.59 | 10.47 | no (just over) | `runs/20261211_212025_a6707d0d` |
| **1 (386 params)** | **5 s** | `glasses_only` | 0.735 | **60.06** | 82.59 | 47.19 | 7.47 | yes | `runs/20261211_212032_9839504a` |
| 1 (386 params) | 1.5 s | `earbuds_glasses` | 0.68 | 70.34 | 81.59 | 61.82 | 10.47 | no (just over) | `runs/20261211_195543_35b5e168` |
| 1 (386 params) | 1.5 s | `glasses_only` | 0.72 | 55.45 | 86.05 | 40.90 | 4.98 | yes | `runs/20261211_195616_cd3d8614` |
| 2 (626 params) | 1.5 s | `earbuds_glasses` | 0.74 | 48.83 | 77.99 | 35.54 | 7.54 | yes | `runs/20261211_200545_7fc7630d` |
| 2 (626 params) | 1.5 s | `glasses_only` | 0.795 | 52.51 | 86.21 | 37.76 | 4.53 | yes | `runs/20261211_200554_8d8aa38c` |

The shipped config uses `tcn_layers=1` with 5 s windows (calibration run `runs/20261211_212016_101a756a`).
`tcn_layers=1` was chosen over `tcn_layers=2` by val F1 on `earbuds_glasses` (75.59 vs 70.01, both with 1.5 s windows), not by test.
The 2-layer model has lower training loss but does worse on new participants.

### Baselines on test (`sample_presence`)

| Baseline | F1 (%) | Precision (%) | Recall (%) | FP/hour |
|---|---:|---:|---:|---:|
| Always positive (one trigger in every sample) | 76.99 | 62.59 | 100.00 | 44.90 |
| Energy only (same candidates, peak glasses energy as score, threshold from val) | 49.75 | 73.87 | 37.50 | 9.96 |
| **Motion std** (raw std of the glasses gyro over the 30 s sample, threshold from val) | **76.19** | **84.47** | **69.39** | **9.58** |

Run: `runs/20261211_195653_255fbafe` (`scripts/run_baselines.py`).

How to read this:

- **A one-feature baseline beats the learned model.** The raw motion level over 30 s gets F1 76.2 % inside the budget. The best model gets 70.3 % and is just over the budget. This is the main open problem of this repo: the model must beat this bar to be useful.
- 62.6 % of test samples are positive. So F1 is high for a detector that always says "yes". It only fails the FP/hour budget.
- The candidate stage still removes no sample: every sample has at least one candidate.

### Feature models over the whole sample (test, `sample_presence`)

The task asks one question per 30 s sample. So these models look at the whole sample at once, on the raw signal.
Two feature sets were tried:

- **compact** (default): 9 named features per device (table above), 18 for `earbuds_glasses`, 9 for `glasses_only`.
- **full**: 15 features per 3-axis group, 30 per device (magnitude stats, per-axis mean and std, posture shift, gait-band power, dominant frequency). Many of them measure almost the same thing.

A first compact try with 5 features per device (gyro std, gyro jerk, gait, posture shift, tilt) got val F1 of only 0.71–0.78, about the same as motion std alone.
Adding where gravity points (axis means) and the mean levels brought it close to the full set.
So head orientation (from the glasses accelerometer) is a key signal, next to the motion level.

Thresholds were chosen on val under `FP/hour <= 10`, and test was read once.

| Model | Features | Profile | Val F1 (%) | Test F1 (%) | Precision (%) | Recall (%) | FP/hour | Test AUC |
|---|---|---|---:|---:|---:|---:|---:|---:|
| Logistic regression | compact (18) | `earbuds_glasses` | 88.25 | 87.78 | 84.50 | 91.33 | 12.58 | 0.892 |
| Gradient boosting | compact (18) | `earbuds_glasses` | 89.11 | **88.31** | 83.70 | 93.45 | 13.67 | 0.905 |
| Logistic regression | full (60) | `earbuds_glasses` | 90.09 | 87.42 | 84.63 | 90.39 | 12.33 | 0.901 |
| Gradient boosting | full (60) | `earbuds_glasses` | 91.82 | **89.34** | 83.10 | 96.60 | 14.75 | 0.933 |
| Logistic regression | compact (9) | `glasses_only` | 82.04 | 84.01 | 80.00 | 88.44 | 16.60 | 0.829 |
| Gradient boosting | compact (9) | `glasses_only` | 84.31 | 81.31 | 80.50 | 82.14 | 14.94 | 0.821 |
| Logistic regression | full (30) | `glasses_only` | 88.45 | 87.38 | 83.07 | 92.18 | 14.11 | 0.885 |
| Gradient boosting | full (30) | `glasses_only` | 90.00 | 89.13 | 86.42 | 92.01 | 10.86 | 0.920 |

Runs: compact `runs/20261211_204531_4355caaa`, full `runs/20261211_203447_4355caaa` (`scripts/run_feature_models.py --feature-set compact|full`, needs `pip install -e ".[features]"`).

For `earbuds_glasses` the compact set is almost as good as the full set, with 18 clear features instead of 60.
For `glasses_only` the compact set loses about 5 F1 points, so the extra features help there.
All feature models beat every `TinyTCN` version.
But all their val thresholds break the FP/hour budget on test (10.9 to 16.6 per hour).
A threshold tuned on 3 val participants does not hold for 3 new ones.
The next section fixes this.

### A threshold that holds for new people (leave-one-participant-out)

Instead of 3 val people, the threshold is now chosen on all 13 train and val people.
Each person is held out once: the model is trained on the other 12 and scores the held-out person.
The threshold is chosen on these out-of-fold scores.
Then the final model is trained on all 13 people, and test is read once.

Two budgets were used to choose the threshold: the target of 10 per hour, and 7 per hour as a safety margin.

Test results (`earbuds_glasses`):

| Method | Features | Budget used to choose | Test F1 (%) | Precision (%) | Recall (%) | Test FP/hour | Within 10/hour on test |
|---|---|---:|---:|---:|---:|---:|---|
| Motion std | 1 | 10 | 78.46 | 81.75 | 75.43 | 12.65 | no |
| Motion std | 1 | 7 | 74.21 | 84.64 | 66.07 | 9.00 | yes |
| Gradient boosting | compact (18) | 10 | 88.41 | 85.53 | 91.50 | 11.62 | no |
| Gradient boosting | compact (18) | 7 | 85.88 | 89.87 | 82.23 | 6.96 | yes |
| Logistic regression | full (60) | 7 | 84.43 | 87.72 | 81.38 | 8.56 | yes |
| Gradient boosting | full (60) | 10 | 89.57 | 84.80 | 94.90 | 12.77 | no |
| **Gradient boosting** | **full (60)** | **7** | **89.46** | **88.06** | **90.90** | **9.26** | **yes** |

Test results (`glasses_only`, budget 7):

| Method | Features | Test F1 (%) | Test FP/hour | Within 10/hour on test |
|---|---|---:|---:|---|
| Gradient boosting | compact (9) | 74.99 | 9.32 | yes |
| Logistic regression | full (30) | 83.63 | 9.13 | yes |
| Gradient boosting | full (30) | 88.18 | 8.88 | yes |

What we learn:

- With budget 10, every method still breaks the budget on test. The reason is that people differ a lot. On the 13 dev people, at the chosen threshold, false alarms range from about 2 per hour for one person to over 20 per hour for another.
- With the safety margin (budget 7 when choosing), all `earbuds_glasses` rows and all but one `glasses_only` row stay within 10 per hour on test. Only compact logistic regression on `glasses_only` still breaks it (13.2 per hour).
- The best method inside the budget is gradient boosting on the full feature set: test F1 89.5 % (`earbuds_glasses`) and 88.2 % (`glasses_only`).
- Under this stricter budget the compact set loses more: 85.9 % vs 89.5 % for `earbuds_glasses`. The compact set is easier to explain. The full set gives the best numbers.

Runs: compact `runs/20261211_205356_4355caaa`, full `runs/20261211_205504_4355caaa` (`scripts/run_feature_models.py --calibration lopo --feature-set compact|full`).

### Threshold-free check (sample-level ROC AUC)

`scripts/sample_auc.py` scores every sample by its max candidate score and reports AUC.
0.5 means no separation.

| Scorer | Profile | Val AUC | Test AUC |
|---|---|---:|---:|
| `tcn_layers=1`, 5 s window | `earbuds_glasses` | 0.845 | 0.814 |
| `tcn_layers=1`, 5 s window | `glasses_only` | 0.798 | 0.751 |
| `tcn_layers=1`, 1.5 s window | `earbuds_glasses` | 0.789 | 0.752 |
| `tcn_layers=1`, 1.5 s window | `glasses_only` | 0.777 | 0.699 |
| `tcn_layers=2`, 1.5 s window | `earbuds_glasses` | 0.756 | 0.692 |
| `tcn_layers=2`, 1.5 s window | `glasses_only` | 0.818 | 0.708 |
| `tcn_layers=1`, old per-sample norm | `earbuds_glasses` | 0.501 | 0.557 |
| Motion std (no model) | glasses gyro | 0.816 | 0.807 |

### Edge benchmark (host CPU)

Measured on a 2-core Intel Xeon @ 2.30 GHz cloud VM, in Python, batch size 1.
This is not an on-device (phone, glasses or MCU) measurement.

`TinyTCN` (1 layer, 5 s windows, PyTorch eager):

| Profile | Params | Checkpoint | Model only, p50 / p95 (ms) | End to end per 30 s sample, p50 / p95 (ms) | Candidates per sample (mean) |
|---|---:|---:|---:|---:|---:|
| `earbuds_glasses` | 386 | 6.0 KB | 0.13 / 0.19 | 1.97 / 3.05 | 7.20 |
| `glasses_only` | 386 | 6.0 KB | 0.07 / 0.09 | 1.80 / 3.41 | 7.20 |

"Model only" is one forward pass on a random 160-frame input (`xrfv2-mobility benchmark`).
"End to end" covers normalization, candidate generation, the model on every candidate window and trigger filtering, on 200 real val samples (`scripts/benchmark_end_to_end.py`).
Runs: `runs/20261211_212118_dc93936e`, `runs/20261211_212122_dc93936e` (model only), `runs/20261211_212121_dc93936e`, `runs/20261211_212125_dc93936e` (end to end).

Feature models (`earbuds_glasses`, scikit-learn, features + model per 30 s sample, 200 val samples):

| Method | Features | Model size (pickled) | Features only, p50 (ms) | Features + model, p50 / p95 (ms) |
|---|---:|---:|---:|---:|
| Logistic regression | 18 | 1.6 KB | 0.51 | 0.76 / 0.84 |
| Gradient boosting | 18 | 383 KB | 0.51 | 2.03 / 2.68 |
| Logistic regression | 60 | 3.0 KB | 1.55 | 1.91 / 3.22 |
| Gradient boosting | 60 | 462 KB | 1.55 | 2.81 / 4.37 |

Run: `runs/20261211_212218_dc93936e` (`scripts/benchmark_feature_models.py`).
Logistic regression is tiny. Gradient boosting is about 100 times larger, mostly because of its 200 trees.

### What "edge" means here (and what it does not)

This repo is designed with edge limits in mind: small models, a false-alarm budget, and CPU timing.
It is not yet a full edge benchmark:

- Nothing was run on a phone, on glasses or on a microcontroller.
- There is no quantization (for example int8), no memory (RAM) measurement and no energy measurement.
- The pipeline reads stored 30 s samples. It is not a streaming, real-time loop from a live sensor.
- Timings are Python on a cloud CPU. Native code on a device can be much faster or slower.

### About the old checkpoint

The February 2026 checkpoint was trained on all 16 participants, on Apple MPS, from a commit with uncommitted changes.
It cannot be used for a held-out score, because it has seen the val and test participants.
Retraining the same 386-parameter model with the current code gives much weaker scores, even on its own training participants (AUC about 0.54 vs 0.75 for the old checkpoint, on 1,000 train-participant samples).
Training on 15 participants did not close the gap (AUC about 0.60).
Shuffling samples every epoch did not close it either.
The cause is not fully found. The per-sample normalization bug was present in both the old and the new runs, so it does not explain this gap. The old result should be treated as not reproducible.

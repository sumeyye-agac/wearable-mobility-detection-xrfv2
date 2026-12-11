# XRF V2 Edge Benchmark: Wearable Event Detection

[![CI](https://img.shields.io/github/actions/workflow/status/sumeyye-agac/wearable-edge-xrfv2-benchmark/ci.yml?branch=main&label=CI)](https://github.com/sumeyye-agac/wearable-edge-xrfv2-benchmark/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB)
![Task](https://img.shields.io/badge/Task-Mobility%20Presence-0A7E8C)
![Split](https://img.shields.io/badge/Split-participant--wise-2E8B57)

This repo contains an end-to-end benchmark for wearable event detection on [XRF V2 (2025)](https://arxiv.org/abs/2501.19034), with a practical sensor setup: **earbuds + smart glasses**.

## What This Repo Does

- Defines a deploy-oriented event task: **Mobility Transition Presence**
- Splits the data by participant into train, val and test
- Trains and evaluates lightweight models on profile-restricted sensors
- Chooses the operating point on val under a false-positive budget (`FP/hour`), then reports test once
- Compares the model with model-free baselines and with feature-based models over the whole 30 s sample
- Produces machine-readable artifacts for every run

## Correction Notice (December 2026)

Earlier versions of this README reported `sample_presence` F1 = 61.17 % for `earbuds_glasses`.
That number was measured on the training data.
The public Kaggle release has no separate test file.
In the local setup, `test_data.h5` and `test_label.json` were links to the train files.
So the "test" split was the same data the model was trained on.
The time scale was also wrong: the code used 0.02 s per frame, but one frame is 30/2048 s.
This made FP/hour look about 1.37 times lower than it was.

This version fixes both problems.
All numbers below come from a participant-wise split.

Two preprocessing bugs were also found and fixed:

- Training normalized every 1.5 s window a second time, but eval and calibration did not. So the model saw different inputs in training and in eval.
- Each 30 s sample was scaled by its own mean and std. This erased the motion level, which is the strongest signal for this task. A quiet sample and a walking sample looked almost the same after scaling. The model scores even went down as real motion went up.

Now the pipeline uses one global mean and std per channel, computed on the train split and saved in the checkpoint.
This raised the test F1 of the default model from 37.7 % to 70.3 %.

Finally, models that look at the whole 30 s sample through hand-made features reached test F1 of about 87–89 %.

## Key Findings

1. **The old result was measured on training data.** `test_data.h5` was a link to `train_data.h5`. The old number was 61 % F1. Retrained and tested on new participants, the same pipeline got 38 %.
2. **Per-sample normalization erased the main signal.** Scaling each 30 s sample by its own mean and std removed the motion level. With one global scale from the train split, the same model went from 38 % to 70 % F1.
3. **One number beat the neural model.** The raw std of the glasses gyro over 30 s (one feature, no training) got 76 % F1. With 1.5 s windows, `TinyTCN` got 70 %, because it never sees the whole sample.
4. **Features over the whole sample work best.** Logistic regression and gradient boosting on whole-sample features reach about 87–90 % F1 and AUC up to 0.94.
5. **Head orientation matters, not only motion.** Five motion-only features per device were no better than the single motion number. Adding where gravity points (axis means) and the mean levels brought the compact set close to the full set.
6. **18 clear features are almost as good as 60 at the normal budget.** For `earbuds_glasses`: 88.3 % vs 89.3 % test F1. Under a stricter budget, and for `glasses_only`, the full set is clearly better.
7. **The window was too short.** The target events last 5–8 s (median 5 s), but `TinyTCN` saw 1.5 s windows. With 5 s windows the same 386-parameter model went from 70 % to 82 % test F1.
8. **The false-alarm budget does not transfer easily to new people.** People differ a lot: at the same threshold, one person gets 2 false alarms per hour and another gets 20. A threshold chosen on 3 val people broke the budget on test. Choosing it with leave-one-participant-out over 13 people, with a safety margin (7 per hour instead of 10), kept test within budget.

## Task Definition

- Positive labels: `Walking (24)`, `Standing Up (26)`, `Lying Down (27)`
- Input: time-series windows from XRF V2 modalities (`airpods`, glasses IMU)
- Output: event triggers + profile-level metrics + calibrated threshold
- Main decision metric: `sample_presence` F1 with `FP/hour <= 10`

A note on the name: the task is called "transition", but `Walking` is a sustained activity, not a transition.
In practice the task asks: "Is the person moving (walking, standing up or lying down) in this window?"

`sample_presence` means: each 30 s sample is one binary decision.
The prediction is positive if at least one trigger fires in the sample.
FP/hour = false-positive samples / total hours of data in the split.

## Data and Split

XRF V2 is not redistributed in this repository.

Expected local layout:

```text
data/raw/xrfv2_kaggle/
  train_data.h5
  train_label.json
  info.json
```

Facts about the Kaggle release, checked against the files:

- It has 9,660 samples from 16 participants and 3 environments.
- Each sample is a 30 s window, resampled to 2,048 frames. One frame is 30/2048 s ≈ 14.6 ms.
- Windows are cut with a 3 s step, so neighbouring samples share 90 % of their data.
- There is no separate test file.

Because of the 90 % overlap, a random sample-level split would leak.
So this repo splits by participant.
The participant id is the first field of `imu_file_names` (for example `3_1_7.h5_12` → participant `3`).

| Split | Participants | Samples | Positive samples |
|---|---|---:|---:|
| train | 0, 1, 2, 4, 5, 7, 8, 12, 13, 14 | 5,925 | 3,737 |
| val | 3, 9, 10 | 1,856 | 1,156 |
| test | 6, 11, 15 | 1,879 | 1,176 |

The split was drawn once with `numpy.random.default_rng(42)` and is fixed in `configs/event_presence_mobility.yaml`.

## Model

The pipeline has two stages:

1. **Candidates:** motion energy from the glasses gyroscope marks active regions. Each region becomes a fixed window of `window_len_s` (5 s by default, 1.5 s before December 2026).
2. **Scoring:** a small frame-wise model scores each window. The window score is the max positive probability. The trigger time is the peak frame.

The model is called `TinyTCN`. Its size depends on `model.tcn_layers`:

- `tcn_layers=1`: no temporal convolution. Each modality goes through a 5-frame moving average, one linear layer (6 → 24) and `tanh`. A learned gate mixes the modalities, and a linear layer (24 → 2) classifies each frame. This is a frame-wise linear baseline with about 0.07 s of context.
- `tcn_layers=2` or `3`: adds 1 or 2 depthwise temporal convolution layers (kernel 5) with residual connections per modality.

Earlier versions shipped `tcn_layers=1` and described it as a TCN. That description was not accurate.

Normalization (`data.normalization`):

- `global` (default): one mean and std per channel from the train split. They are saved in the checkpoint, and eval, calibration and the timing script read them from there.
- `per_sample`: the old behaviour. Each 30 s sample is scaled by its own mean and std. Kept only for comparison.

## Deployment Profiles

| Profile | Sensors | Purpose |
|---|---|---|
| `earbuds_glasses` | `airpods + imu_gl` | default profile |
| `glasses_only` | `imu_gl` | fallback profile |
| `all_imu` | all IMU streams | diagnostic upper bound (needs the full IMU tensor) |
| `wifi_all` | Wi-Fi + all IMU | non-product upper bound (needs Wi-Fi; not loaded by default) |

All models are trained with the `earbuds_glasses` profile. `glasses_only` uses the same checkpoint with the earbuds input dropped.

## Methods at a Glance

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

The 9 compact features per device (`src/xrfv2_edge_tal/event/features.py`, `compact_features`):

| Feature | Meaning |
|---|---|
| `motion` | how much it moves: std of the channels 3–5 magnitude |
| `jerk` | how sharp the movement is: mean frame-to-frame change of that magnitude |
| `gait` | walking rhythm: share of channels 0–2 power at 0.5–3 Hz |
| `posture_shift` | body position change: channels 0–2 mean at the end minus at the start |
| `orient_ax0`, `orient_ax1`, `orient_ax2` | how the head is held: channels 0–2 mean per axis (where gravity points) |
| `level_g0`, `level_g1` | mean magnitude of channels 0–2 and 3–5 |

## Results

All models were trained on the train participants with seed 42 and global normalization.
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

A first compact try with 5 features per device (motion, jerk, gait, posture shift, tilt) got val F1 of only 0.71–0.78, about the same as motion std alone.
Adding where gravity points (axis means) and the mean levels brought it close to the full set.
So head orientation is a key signal, next to the motion level.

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

"Model only" is one forward pass on a random 160-frame input (`xrfv2-edge-tal benchmark`).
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

## Quickstart (No Dataset)

```bash
pip install -e ".[dev]"
xrfv2-edge-tal event-train --config configs/event_presence_mobility.yaml --adapter dummy
xrfv2-edge-tal event-eval --config configs/event_presence_mobility.yaml --adapter dummy --checkpoint runs/<train_run_id>/checkpoints/last.npz --profiles earbuds_glasses,glasses_only
```

## Full Reproduction (One Command)

```bash
python scripts/reproduce_full_run.py \
  --config configs/event_presence_mobility.yaml \
  --adapter xrfv2 \
  --data-root data/raw/xrfv2_kaggle \
  --seed 42 \
  --train-profile earbuds_glasses \
  --profiles earbuds_glasses,glasses_only
```

The script trains, calibrates on val, evaluates each profile once on test at its own val threshold, and runs both benchmarks.
It writes `runs/repro_full_latest.json` and `runs/<calibrate_run_id>/repro_manifest.json`.

Baselines:

```bash
python scripts/run_baselines.py --config configs/event_presence_mobility.yaml --data-root data/raw/xrfv2_kaggle
```

## Run On Real XRF V2 (Manual Steps)

```bash
xrfv2-edge-tal inspect --adapter xrfv2 --data-root data/raw/xrfv2_kaggle --list-modalities --show-shapes

xrfv2-edge-tal event-train \
  --config configs/event_presence_mobility.yaml \
  --adapter xrfv2 --data-root data/raw/xrfv2_kaggle \
  --profile earbuds_glasses \
  --override train.max_train_samples=0

# thresholds are chosen on the val split (eval.calibration_split)
xrfv2-edge-tal event-calibrate \
  --config configs/event_presence_mobility.yaml \
  --adapter xrfv2 --data-root data/raw/xrfv2_kaggle \
  --checkpoint runs/<train_run_id>/checkpoints/last.npz \
  --profiles earbuds_glasses,glasses_only \
  --metric-mode sample_presence --fp-hour-budget 10 \
  --override eval.max_eval_samples=0

# then evaluate each profile once on test at its val threshold
xrfv2-edge-tal event-eval \
  --config configs/event_presence_mobility.yaml \
  --adapter xrfv2 --data-root data/raw/xrfv2_kaggle \
  --checkpoint runs/<train_run_id>/checkpoints/last.npz \
  --profile earbuds_glasses --profiles earbuds_glasses \
  --override eval.max_eval_samples=0 \
  --override eval.trigger.threshold=<val threshold>
```

## Limits

- A one-feature baseline (raw motion std) beats every `TinyTCN` model.
- The FP/hour budget holds on test only with a safety margin (budget 7 when choosing). False alarms differ a lot from person to person.
- One training seed per model. Differences of a few F1 points may be noise.
- Only 3 participants are in test, so the numbers depend on who they are. Leave-one-participant-out would be stronger.
- The glasses IMU is assumed to be receiver index 0 of the `imu` tensor, and its gyro to be channels 3–5, as in earlier versions. This mapping is not checked against the dataset paper.
- Latency is measured on a host CPU in Python. It is not an on-device measurement. There is no quantization, memory or energy measurement, and no streaming loop.
- `onset_strict` and `within_segment` scores stay low because the trigger fires at the peak frame of a candidate window, not at the event start.

## Docs

- deploy spec: `docs/event/mobility_transition_spec.md`
- results ledger: `docs/event/results_latest.md`
- dataset notes: `docs/dataset_xrfv2.md`
- artifact contract: `docs/artifact_contract.md`

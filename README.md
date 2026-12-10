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
- Compares the model with two model-free baselines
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
They are much lower, and they are the honest numbers.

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

1. **Candidates:** motion energy from the glasses gyroscope marks active regions. Each region becomes a fixed 1.5 s window.
2. **Scoring:** a small frame-wise model scores each window. The window score is the max positive probability. The trigger time is the peak frame.

The model is called `TinyTCN`. Its size depends on `model.tcn_layers`:

- `tcn_layers=1`: no temporal convolution. Each modality goes through a 5-frame moving average, one linear layer (6 → 24) and `tanh`. A learned gate mixes the modalities, and a linear layer (24 → 2) classifies each frame. This is a frame-wise linear baseline with about 0.07 s of context.
- `tcn_layers=2` or `3`: adds 1 or 2 depthwise temporal convolution layers (kernel 5) with residual connections per modality.

Earlier versions shipped `tcn_layers=1` and described it as a TCN. That description was not accurate.

## Deployment Profiles

| Profile | Sensors | Purpose |
|---|---|---|
| `earbuds_glasses` | `airpods + imu_gl` | default profile |
| `glasses_only` | `imu_gl` | fallback profile |
| `all_imu` | all IMU streams | diagnostic upper bound (needs the full IMU tensor) |
| `wifi_all` | Wi-Fi + all IMU | non-product upper bound (needs Wi-Fi; not loaded by default) |

All models are trained with the `earbuds_glasses` profile. `glasses_only` uses the same checkpoint with the earbuds input dropped.

## Results

All models were trained on the train participants with seed 42.
Thresholds were chosen on val under `FP/hour <= 10`.
Test was used once per row, at that row's val threshold.

### Model on test (`sample_presence`)

| `tcn_layers` | Profile | Val threshold | F1 (%) | Precision (%) | Recall (%) | FP/hour | Budget met on test | Eval run |
|---|---|---:|---:|---:|---:|---:|---|---|
| 1 (386 params) | `earbuds_glasses` | 0.765 | **37.68** | 66.59 | 26.28 | 9.90 | yes | `runs/20261210_104810_11071ff9` |
| 1 (386 params) | `glasses_only` | 0.795 | **45.46** | 65.91 | 34.69 | 13.48 | no | `runs/20261210_105402_36101370` |
| 2 (626 params) | `earbuds_glasses` | 0.825 | **48.64** | 69.79 | 37.33 | 12.13 | no | `runs/20261210_094335_36b5929c` |
| 2 (626 params) | `glasses_only` | 0.83 | **33.75** | 64.35 | 22.87 | 9.52 | yes | `runs/20261210_095314_071d9e6e` |

The shipped config uses `tcn_layers=2`.
It was chosen over `tcn_layers=1` by val F1 on `earbuds_glasses` (42.48 vs 35.44), not by test.
A `tcn_layers=3` run did not finish within the 2-hour compute limit, so it is not reported.

Two thresholds chosen on val break the FP/hour budget on test.
This shows that a budget met on 3 val participants does not carry over safely to new people.

### Baselines on test (`sample_presence`)

| Baseline | F1 (%) | Precision (%) | Recall (%) | FP/hour |
|---|---:|---:|---:|---:|
| Always positive (one trigger in every sample) | 76.99 | 62.59 | 100.00 | 44.90 |
| Energy only (same candidates, peak glasses energy as score, threshold from val) | 9.78 | 55.75 | 5.36 | 3.19 |

Run: `runs/20261210_082738_467a7be9` (`scripts/run_baselines.py`).

How to read this:

- 62.6 % of test samples are positive. So F1 is high for a detector that always says "yes". It only fails the FP/hour budget.
- The candidate stage removes nothing: every sample has at least one candidate. All filtering is done by the model score.
- The model is better than the energy-only baseline inside the budget, but it is still weak.

### Threshold-free check (sample-level ROC AUC)

`scripts/sample_auc.py` scores every sample by its max candidate score and reports AUC.
0.5 means no separation.

| `tcn_layers` | Profile | Val AUC | Test AUC |
|---|---|---:|---:|
| 1 | `earbuds_glasses` | 0.501 | 0.557 |
| 1 | `glasses_only` | 0.575 | 0.565 |
| 2 | `earbuds_glasses` | 0.547 | 0.567 |
| 2 | `glasses_only` | 0.510 | 0.542 |

The scores barely separate positive and negative samples on new participants.
This is the main open problem of this repo.

### Edge benchmark (`tcn_layers=2`, host CPU)

Measured on a 2-core Intel Xeon @ 2.30 GHz cloud VM, PyTorch eager, batch size 1.
This is not an on-device (phone, glasses or MCU) measurement.

| Profile | Params | Checkpoint | Model only, p50 / p95 (ms) | End to end per 30 s sample, p50 / p95 (ms) | Candidates per sample (mean) |
|---|---:|---:|---:|---:|---:|
| `earbuds_glasses` | 626 | 7.1 KB | 0.40 / 0.65 | 3.60 / 4.79 | 7.55 |
| `glasses_only` | 626 | 7.1 KB | 0.18 / 0.25 | 2.16 / 3.06 | 7.55 |

"Model only" is one forward pass on a random 160-frame input (`xrfv2-edge-tal benchmark`).
"End to end" covers normalization, candidate generation, the model on every candidate window and trigger filtering, on 200 real val samples (`scripts/benchmark_end_to_end.py`).
Runs: `runs/20261210_104301_1f9a5ab4`, `runs/20261210_104305_1f9a5ab4`, `runs/20261210_104304_1f9a5ab4`, `runs/20261210_104307_1f9a5ab4`.

### About the old checkpoint

The February 2026 checkpoint was trained on all 16 participants, on Apple MPS, from a commit with uncommitted changes.
It cannot be used for a held-out score, because it has seen the val and test participants.
Retraining the same 386-parameter model with the current code gives much weaker scores, even on its own training participants (AUC about 0.54 vs 0.75 for the old checkpoint, on 1,000 train-participant samples).
Training on 15 participants did not close the gap (AUC about 0.60).
Shuffling samples every epoch did not close it either.
The cause is not found. The old result should be treated as not reproducible.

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

- One training seed per model. Differences of a few F1 points may be noise.
- Only 3 participants are in test, so the numbers depend on who they are. Leave-one-participant-out would be stronger.
- The glasses IMU is assumed to be receiver index 0 of the `imu` tensor, as in earlier versions. This mapping is not checked against the dataset paper.
- Latency is measured on a host CPU in Python. It is not an on-device measurement.
- `onset_strict` and `within_segment` scores stay low because the trigger fires at the peak frame of a 1.5 s window, not at the event start.

## Docs

- deploy spec: `docs/event/mobility_transition_spec.md`
- results ledger: `docs/event/results_latest.md`
- dataset notes: `docs/dataset_xrfv2.md`
- artifact contract: `docs/artifact_contract.md`

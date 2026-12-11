# Mobility Detection from Earbuds and Smart Glasses (XRF V2)

[![CI](https://img.shields.io/github/actions/workflow/status/sumeyye-agac/wearable-edge-xrfv2-benchmark/ci.yml?branch=main&label=CI)](https://github.com/sumeyye-agac/wearable-edge-xrfv2-benchmark/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB)
![Evaluation](https://img.shields.io/badge/Evaluation-leave--one--participant--out-2E8B57)

Is the person walking, standing up or lying down in the last 30 seconds?
This repo answers that question from the motion sensors in earbuds and smart glasses, with a limit on false alarms.

Earbuds and glasses are worn all day, so they could notice when someone gets up or lies down, for example for fall-risk or activity monitoring.
But a detector that raises too many false alarms gets switched off.
So every result here is measured under a budget of at most 10 false alarms per hour.

**What I did**

- Used the [XRF V2](https://arxiv.org/abs/2501.19034) dataset (16 people, 3 rooms) and kept only the sensors people already wear: AirPods and a glasses IMU.
- Split the data by person, because the 30 s samples overlap by 90 % and come from the same people.
- Built baselines first: "always yes", one motion number, and a motion-energy rule.
- Compared a small neural model (`TinyTCN`, 386 parameters) with feature-based models (logistic regression, gradient boosting).
- Chose every threshold without the person being tested, with a safety margin, and evaluated each of the 16 people once (leave-one-participant-out).
- Audited my own earlier results and fixed what was wrong (see [What changed](#what-changed-in-december-2026)).

**Built with:** Python, NumPy, PyTorch, scikit-learn, h5py.

## What I found

Main result: leave-one-participant-out over all 16 people, AirPods + glasses (`earbuds_glasses`).

| Method | Input | Size | F1 (%) | F1 per person (%) | False alarms / hour | People within budget |
|---|---|---|---:|---:|---:|---:|
| Motion std (1 rule) | glasses gyro, whole 30 s | 1 threshold | 66.7 | 66.1 ± 9.8 | 7.0 | 13/16 |
| Logistic regression | 18 named features, whole 30 s | 19 weights + scaler, 1.6 KB | 83.5 | 83.4 ± 4.6 | 6.8 | 13/16 |
| Gradient boosting | 18 named features | 200 trees, 383 KB | 84.7 | 84.7 ± 3.6 | 6.8 | 13/16 |
| **Gradient boosting** | **60 features** | 200 trees, 462 KB | **89.8** | **89.9 ± 3.0** | **6.6** | **14/16** |

With the glasses alone, the best method gets 87.7 % F1.
On the fixed 3-person test split, `TinyTCN` gets 82.3 % F1 with 5 s windows (it was not run 16 times).

**Key findings**

1. **Features over the whole 30 s work best.** They beat the small neural model, which only looks at short windows.
2. **Motion level and head orientation are the main signals.** Motion-only features were no better than one motion number. Adding where gravity points on the glasses brought a big jump.
3. **18 clear features are a good trade-off.** They lose about 5 F1 points against 60 features, but every feature has a plain meaning and the logistic regression is only 1.6 KB.
4. **People differ a lot.** At the same threshold, one person gets about 1 false alarm per hour and another about 18. A threshold chosen on 3 people broke the budget on new people; choosing it on many people with a safety margin (7 instead of 10) kept 14 of 16 people within budget.
5. **Normalization can erase the signal.** Scaling each 30 s sample by its own statistics removed the motion level. One global scale from the training data fixed it (`TinyTCN` F1 38 % → 70 %).
6. **The window has to fit the event.** The events last 5–8 s. With 5 s windows instead of 1.5 s, `TinyTCN` went from 70 % to 82 % F1.

All tables, the window sweep, the timing results and every run id are in [docs/results.md](docs/results.md).

## How it works

```text
30 s of AirPods + glasses IMU
  ├─ feature models: 18 or 60 features over the whole sample → logistic regression / gradient boosting → score
  └─ TinyTCN: motion-energy candidates → 5 s windows → frame scores → max → score
score ≥ threshold (chosen on other people, budget 7/hour) → "moving" / "not moving"
```

The 18 compact features are 9 per device (`src/xrfv2_mobility/event/features.py`):

| Feature | Meaning |
|---|---|
| `gyro_std`, `gyro_jerk` | how much and how sharply the device turns |
| `acc_gait` | walking rhythm: accelerometer power at 0.5–3 Hz |
| `acc_shift` | posture change between the start and the end of the sample |
| `acc_mean_x/y/z` | glasses: where gravity points (head orientation); AirPods: mean user acceleration |
| `acc_level`, `gyro_level` | mean accelerometer and gyroscope level |

Positive labels are `Walking`, `Standing Up` and `Lying Down`.
A sample is positive if one of them happens in it. About 63 % of samples are positive, so "always yes" gets 77 % F1 but 45 false alarms per hour.
Sensor and channel order were checked against the official XRF V2 loader and the data ([docs/dataset_xrfv2.md](docs/dataset_xrfv2.md)).

## What changed in December 2026

An earlier version of this repo reported 61 % F1 for `TinyTCN`. That number was wrong:

- `test_data.h5` was a link to `train_data.h5`, so the "test" score was a training score. The Kaggle release has no separate test file.
- The code used 0.02 s per frame; the real value is 30/2048 s. False alarms per hour looked 1.37 times too low.
- Training normalized each window again, but evaluation did not.
- Each sample was normalized by its own statistics, which erased the motion level.
- The candidate window (1.5 s) was much shorter than the events (5–8 s).

All of these are fixed. The commit history shows each step.

## Limits

- 16 people in 3 rooms of one lab; daily life will be harder.
- The 30 s samples are cut in advance. This is not a streaming, real-time system.
- Timing is Python on a cloud CPU (features + model: 0.8–2.8 ms per sample). Nothing was run on a phone, glasses or a microcontroller, and there is no quantization, memory or energy measurement.
- 2 of 16 people still get more than 10 false alarms per hour with the best method.
- The neural model was tuned less than the feature models and was not part of the 16-person evaluation.

## Future work

- Repeat the runs with several random seeds and report confidence intervals (all results use seed 42).
- Run `TinyTCN` in the 16-person evaluation, and try 8 s windows (best on validation).
- Measure on a device: export the logistic regression and the feature code to a phone or microcontroller, with memory and energy.
- Per-person calibration for the people with many false alarms.

## Run it

Python 3.10+. The dataset is not included; download it from the [XRF V2 Kaggle page](https://www.kaggle.com/datasets/anonymous20251/xrfv2dataset) into:

```text
data/raw/xrfv2_kaggle/
  train_data.h5
  train_label.json
  info.json
```

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,features]"
pytest -q                                          # runs without the dataset

# main result: 16-person evaluation of the feature models
python scripts/evaluate_all_participants.py

# baselines and feature models on the fixed split
python scripts/run_baselines.py
python scripts/run_feature_models.py --calibration lopo --feature-set compact

# TinyTCN: train, choose thresholds on val, evaluate on test, time it
python scripts/reproduce_full_run.py --adapter xrfv2 --data-root data/raw/xrfv2_kaggle
python scripts/benchmark_feature_models.py
```

Each run writes a folder under `runs/` with its config, git state, data fingerprint and metrics ([docs/artifact_contract.md](docs/artifact_contract.md)).

## Data and citation

Bo Lan, Pei Li, Jiaxi Yin, Yunpeng Song, Ge Wang, Han Ding, Jinsong Han, Fei Wang. *XRF V2: A Dataset for Action Summarization with Wi-Fi Signals, and IMUs in Phones, Watches, Earbuds, and Glasses.* [arXiv:2501.19034](https://arxiv.org/abs/2501.19034). The dataset is not redistributed here.

## License

[MIT](LICENSE)

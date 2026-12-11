# AI Agent Instructions

This repository is centered on one flagship track:

- **Deploy-ready wearable event detection on XRF V2**
- default product profile: `earbuds_glasses` (`airpods + imu_gl`)
- fallback profile: `glasses_only`

## Core commands

- install: `pip install -e ".[dev]"`
- lint: `ruff check .`
- format: `ruff format .`
- tests: `pytest -q`

## Data contract

Expected raw folder:

```text
data/raw/xrfv2_kaggle/
  train_data.h5
  train_label.json
  info.json
```

The Kaggle release has no separate test file. Train, val and test are split by
participant inside `train_data.h5` (`data.participant_split` in the config).
Never evaluate on data the model was trained on.

Use:

- `xrfv2-mobility inspect --adapter xrfv2 --data-root data/raw/xrfv2_kaggle --list-modalities --show-shapes`

## Event pipeline commands

- train: `xrfv2-mobility event-train --config configs/event_presence_mobility.yaml --adapter xrfv2 --data-root data/raw/xrfv2_kaggle --profile glasses_only`
- eval: `xrfv2-mobility event-eval --config configs/event_presence_mobility.yaml --adapter xrfv2 --data-root data/raw/xrfv2_kaggle --checkpoint runs/<run_id>/checkpoints/last.npz --profiles earbuds_glasses,glasses_only`
- calibrate (on val, `eval.calibration_split`): `xrfv2-mobility event-calibrate --config configs/event_presence_mobility.yaml --adapter xrfv2 --data-root data/raw/xrfv2_kaggle --checkpoint runs/<run_id>/checkpoints/last.npz --profiles earbuds_glasses,glasses_only --metric-mode sample_presence --fp-hour-budget 10`

## Output artifacts

All run artifacts are under `runs/<run_id>/`. Required files are documented in:

- `docs/artifact_contract.md`
- `docs/event/results_latest.md`

# XRF V2 Dataset Access

This repository does **not** redistribute XRF V2.

## Source

Obtain the dataset from the **Official XRFV2 repo** and linked release channels.

## Expected Local Directory

Point CLI commands to a directory containing:
- `train_data.h5`
- `train_label.json`
- `info.json`

Example:

```text
data/raw/xrfv2_kaggle/
  train_data.h5
  train_label.json
  info.json
```

`test_data.h5` and `test_label.json` are only needed if you turn off
`data.participant_split`. The public Kaggle release does not include them.
Do not create them as links to the train files: then "test" is training data.

## Participant split

- 9,660 samples, 16 participants, 3 environments.
- Each sample is a 30 s window resampled to 2,048 frames (one frame = 30/2048 s).
- Windows are cut with a 3 s step, so neighbouring samples overlap by 90 %.
- The participant id is the first field of `imu_file_names` (`3_1_7.h5_12` -> `3`).
- The config fixes val participants `3, 9, 10` and test participants `6, 11, 15`.

## IMU Scope In This Repo

XRF V2 may include IMU from phone/watch/earbuds/glasses. This flagship track defaults to:
- `earbuds_glasses` (primary)
- `glasses_only` (fallback)

`all_imu` can be used only as a diagnostic upper-bound profile.

## Validation Behavior

`XRFV2H5Adapter` validates required files and raises actionable errors for:
- missing required files
- unresolved modality datasets in H5
- unsupported label schema

Supported label segment formats include:
- `[start, end, label]`
- `[start, end, score, label]` (score ignored)
- dict with `start`, `end`, `label`
- nested modality-specific lists

## Sample Rate Note

Earbuds streams can differ from others (often 25Hz vs 50Hz). In the Kaggle
release every modality is already resampled to 2,048 frames per 30 s window,
so `eval.frame_time_s` is 30/2048 s.

## Redistribution Policy

Never commit raw data or generated runs. `.gitignore` excludes `data/`, `runs/`, checkpoints, ONNX, and large artifacts.

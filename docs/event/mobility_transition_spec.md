# Mobility Transition Deploy Spec

## Deploy objective

This deploy track uses a simplified, product-friendly objective:

- Event class: `Walking (24)` OR `Standing Up (26)` OR `Lying Down (27)`
- Sensors: earbuds + glasses (`earbuds_glasses`) with glasses-only fallback
- Primary metric: `sample_presence` F1 under `FP/hour <= 10`

Model input/output:

- Input: profile-filtered IMU windows (`airpods + imu_gl` by default)
- Output: discrete event triggers and profile-level metrics

`sample_presence` means:

- Each sample window is binary (`event present` / `not present`).
- Prediction is positive if at least one trigger is emitted in that sample.

This is intentionally simpler than strict trigger localization and better aligned with deploy gates.

## Pipeline

- TinyTCN, hierarchical candidate generation from glasses IMU energy
- Candidate scoring: max positive probability
- Trigger timing: peak frame
- Calibration: threshold + cooldown sweep by profile, on the val split

## Latest operating point

Shipped setting: `tcn_layers=1`, global normalization, trained on the train participants.
Thresholds come from the val split (`runs/20261211_195238_9e073ccb`):

- `earbuds_glasses`: threshold `0.68`, cooldown `0.0s`
- `glasses_only`: threshold `0.72`, cooldown `0.0s`

Test results at these thresholds are in `docs/event/results_latest.md`.
A one-feature motion-std baseline is still better on test (F1 0.762 vs 0.703).
Feature models over the whole sample reach test F1 0.87–0.89, but break the FP/hour budget on test.

## Commands

```bash
xrfv2-edge-tal event-train \
  --config configs/event_presence_mobility.yaml \
  --adapter xrfv2 --data-root data/raw/xrfv2_kaggle \
  --profile glasses_only

xrfv2-edge-tal event-calibrate \
  --config configs/event_presence_mobility.yaml \
  --adapter xrfv2 --data-root data/raw/xrfv2_kaggle \
  --checkpoint runs/<train_run>/checkpoints/last.npz \
  --profiles earbuds_glasses,glasses_only \
  --metric-mode sample_presence --fp-hour-budget 10
```

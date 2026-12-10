# Latest Event Results

## Deploy track

- task: **Mobility Transition Presence**
- labels: `[24, 26, 27]` (Walking, Standing Up, Lying Down)
- target: `sample_presence` F1 under `FP/hour <= 10`
- split: by participant (val `3, 9, 10`, test `6, 11, 15`, all others train)
- thresholds: chosen on val, then test is read once

## Runs (December 2026)

| Step | `tcn_layers=1` | `tcn_layers=2` |
|---|---|---|
| train | `runs/20261210_082448_350e08f3` | `runs/20261210_082946_21f62486` |
| calibrate (val) | `runs/20261210_084501_c95c3e04` | `runs/20261210_092759_c95c3e04` |
| eval `earbuds_glasses` (test) | `runs/20261210_104810_11071ff9` | `runs/20261210_094335_36b5929c` |
| eval `glasses_only` (test) | `runs/20261210_105402_36101370` | `runs/20261210_095314_071d9e6e` |

Baselines: `runs/20261210_082738_467a7be9`.
Benchmarks (`tcn_layers=2`): `runs/20261210_104301_1f9a5ab4`, `runs/20261210_104305_1f9a5ab4` (model only), `runs/20261210_104304_1f9a5ab4`, `runs/20261210_104307_1f9a5ab4` (end to end).

Training facts (train split, 5,925 samples, 3 epochs, CPU):

- `tcn_layers=1`: 259,548 steps, about 5 minutes
- `tcn_layers=2`: about 31 minutes
- `tcn_layers=3`: stopped by the 2-hour compute limit, no checkpoint

## Val operating points (`FP/hour <= 10`)

| `tcn_layers` | Profile | Threshold | F1 | Precision | Recall | FP/hour |
|---|---|---:|---:|---:|---:|---:|
| 1 | `earbuds_glasses` | 0.765 | 0.3544 | 0.6535 | 0.2431 | 9.63 |
| 1 | `glasses_only` | 0.795 | 0.4260 | 0.7187 | 0.3028 | 8.86 |
| 2 | `earbuds_glasses` | 0.825 | 0.4248 | 0.7166 | 0.3019 | 8.92 |
| 2 | `glasses_only` | 0.83 | 0.3081 | 0.6118 | 0.2059 | 9.76 |

## Test at the val thresholds

| `tcn_layers` | Profile | F1 | Precision | Recall | FP/hour | TP / FP / FN |
|---|---|---:|---:|---:|---:|---|
| 1 | `earbuds_glasses` | 0.3768 | 0.6659 | 0.2628 | 9.90 | 309 / 155 / 867 |
| 1 | `glasses_only` | 0.4546 | 0.6591 | 0.3469 | 13.48 | 408 / 211 / 768 |
| 2 | `earbuds_glasses` | 0.4864 | 0.6979 | 0.3733 | 12.13 | 439 / 190 / 737 |
| 2 | `glasses_only` | 0.3375 | 0.6435 | 0.2287 | 9.52 | 269 / 149 / 907 |

## Earlier numbers (withdrawn)

The February 2026 ledger reported F1 0.6117 at threshold 0.835 for `earbuds_glasses`.
That evaluation used `test_data.h5`, which was a link to `train_data.h5`.
The threshold grid also included the value that was then reported.
Those numbers are training-set numbers and are withdrawn.

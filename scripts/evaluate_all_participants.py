#!/usr/bin/env python3
"""Leave-one-participant-out over all 16 people for the feature models.

For each person, the other 15 choose the threshold (inner grouped CV) and
train the model; the held-out person is scored once. Reports pooled metrics
and the spread across people. Needs scikit-learn: pip install -e ".[features]"
"""

from __future__ import annotations

import argparse

from xrfv2_mobility.config import load_yaml_config
from xrfv2_mobility.event.feature_model import evaluate_all_participants


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default="configs/event_presence_mobility.yaml")
    p.add_argument("--data-root", default="data/raw/xrfv2_kaggle")
    p.add_argument("--output-dir", default="runs")
    a = p.parse_args()
    run_dir = evaluate_all_participants(
        config=load_yaml_config(a.config), data_root=a.data_root, output_dir=a.output_dir
    )
    print(f"All-participant run dir: {run_dir}")


if __name__ == "__main__":
    main()

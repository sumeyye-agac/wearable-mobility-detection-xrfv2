#!/usr/bin/env python3
"""Train feature-based sample classifiers (logistic regression, gradient boosting).

Thresholds are chosen on val under the FP/hour budget; test is read once.
Needs scikit-learn: pip install -e ".[features]"
"""

from __future__ import annotations

import argparse

from xrfv2_mobility.config import load_yaml_config
from xrfv2_mobility.event.feature_model import run_feature_models, run_feature_models_lopo


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default="configs/event_presence_mobility.yaml")
    p.add_argument("--adapter", default="xrfv2")
    p.add_argument("--data-root", default="data/raw/xrfv2_kaggle")
    p.add_argument("--profiles", default="earbuds_glasses,glasses_only")
    p.add_argument("--fp-hour-budget", type=float, default=10.0)
    p.add_argument("--output-dir", default="runs")
    p.add_argument(
        "--feature-set",
        choices=["full", "compact"],
        default="compact",
        help="compact: 5 named features per modality; full: 30 per modality",
    )
    p.add_argument(
        "--calibration",
        choices=["val", "lopo"],
        default="lopo",
        help="val: threshold from the 3 val participants; "
        "lopo: leave-one-participant-out over train + val (13 people)",
    )
    a = p.parse_args()
    profiles = tuple(x.strip() for x in a.profiles.split(",") if x.strip())
    if a.calibration == "lopo":
        run_dir = run_feature_models_lopo(
            config=load_yaml_config(a.config),
            data_root=a.data_root,
            adapter_name=a.adapter,
            output_dir=a.output_dir,
            profiles=profiles,
            feature_set=a.feature_set,
        )
        print(f"Feature models run dir: {run_dir}")
        return
    run_dir = run_feature_models(
        config=load_yaml_config(a.config),
        data_root=a.data_root,
        adapter_name=a.adapter,
        output_dir=a.output_dir,
        profiles=profiles,
        fp_hour_budget=a.fp_hour_budget,
        feature_set=a.feature_set,
    )
    print(f"Feature models run dir: {run_dir}")


if __name__ == "__main__":
    main()

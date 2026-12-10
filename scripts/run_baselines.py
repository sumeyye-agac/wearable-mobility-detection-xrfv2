#!/usr/bin/env python3
"""Run the model-free baselines (always-positive, energy-only) on the event track."""

from __future__ import annotations

import argparse

from xrfv2_edge_tal.config import load_yaml_config
from xrfv2_edge_tal.event.baselines import run_baselines


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default="configs/event_presence_mobility.yaml")
    p.add_argument("--adapter", default="xrfv2")
    p.add_argument("--data-root", default="data/raw/xrfv2_kaggle")
    p.add_argument("--profile", default="glasses_only")
    p.add_argument("--fp-hour-budget", type=float, default=10.0)
    p.add_argument("--output-dir", default="runs")
    p.add_argument("--max-eval-samples", type=int, default=None)
    a = p.parse_args()
    cfg = load_yaml_config(a.config)
    if a.max_eval_samples is not None:
        cfg.setdefault("eval", {})["max_eval_samples"] = a.max_eval_samples
    run_dir = run_baselines(
        config=cfg,
        data_root=a.data_root,
        adapter_name=a.adapter,
        output_dir=a.output_dir,
        profile_name=a.profile,
        fp_hour_budget=a.fp_hour_budget,
    )
    print(f"Baselines run dir: {run_dir}")


if __name__ == "__main__":
    main()

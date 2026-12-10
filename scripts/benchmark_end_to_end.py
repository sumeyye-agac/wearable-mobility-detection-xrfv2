#!/usr/bin/env python3
"""Time the full event pipeline per 30 s sample on host CPU (not on-device)."""

from __future__ import annotations

import argparse

from xrfv2_edge_tal.config import load_yaml_config
from xrfv2_edge_tal.event.latency_e2e import benchmark_end_to_end


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default="configs/event_presence_mobility.yaml")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--adapter", default="xrfv2")
    p.add_argument("--data-root", default="data/raw/xrfv2_kaggle")
    p.add_argument("--profile", default="earbuds_glasses")
    p.add_argument("--split", default="val")
    p.add_argument("--num-samples", type=int, default=100)
    p.add_argument("--output-dir", default="runs")
    a = p.parse_args()
    run_dir = benchmark_end_to_end(
        checkpoint=a.checkpoint,
        config=load_yaml_config(a.config),
        data_root=a.data_root,
        adapter_name=a.adapter,
        profile_name=a.profile,
        split=a.split,
        num_samples=a.num_samples,
        output_dir=a.output_dir,
    )
    print(f"End-to-end benchmark run dir: {run_dir}")


if __name__ == "__main__":
    main()

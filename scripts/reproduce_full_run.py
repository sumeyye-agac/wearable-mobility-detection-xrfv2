#!/usr/bin/env python3
"""Run the full pipeline and save a manifest.

Order: train -> calibrate thresholds on the val split -> evaluate each profile
once on the test split at its own val threshold -> model-only and end-to-end
CPU benchmarks.
"""

from __future__ import annotations

import argparse
import json
import subprocess
from datetime import datetime
from pathlib import Path

from xrfv2_edge_tal.reproduce import extract_run_dir


def _exec(cmd: list[str]) -> str:
    proc = subprocess.run(cmd, check=False, capture_output=True, text=True)
    stdout = proc.stdout or ""
    stderr = proc.stderr or ""
    if proc.returncode != 0:
        raise RuntimeError(
            f"Command failed ({proc.returncode}): {' '.join(cmd)}\nstdout:\n{stdout}\nstderr:\n{stderr}"
        )
    return stdout


def _git_head() -> str:
    proc = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        check=False,
        capture_output=True,
        text=True,
    )
    if proc.returncode == 0:
        return (proc.stdout or "").strip()
    return "unknown"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/event_presence_mobility.yaml")
    parser.add_argument("--adapter", default="xrfv2", choices=["dummy", "xrfv2"])
    parser.add_argument("--data-root", default="data/raw/xrfv2_kaggle")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-profile", default="earbuds_glasses")
    parser.add_argument("--profiles", default="earbuds_glasses,glasses_only")
    parser.add_argument("--train-device", default="auto")
    parser.add_argument("--eval-device", default="auto")
    parser.add_argument("--fp-hour-budget", type=float, default=10.0)
    parser.add_argument(
        "--thresholds",
        default=",".join(f"{i / 200:.3f}" for i in range(10, 200)),
        help="Threshold grid searched on the val split (default 0.050..0.995, step 0.005)",
    )
    parser.add_argument("--cooldowns", default="0.00")
    parser.add_argument(
        "--output",
        default="runs/repro_full_latest.json",
        help="Path to summary manifest JSON",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    train_cmd = [
        "xrfv2-edge-tal",
        "event-train",
        "--config",
        str(args.config),
        "--adapter",
        str(args.adapter),
        "--data-root",
        str(args.data_root),
        "--profile",
        str(args.train_profile),
        "--seed",
        str(int(args.seed)),
        "--override",
        "train.max_train_samples=0",
        "--override",
        f"runtime.device={args.train_device}",
    ]
    train_out = _exec(train_cmd)
    train_run = extract_run_dir(train_out)
    checkpoint = f"{train_run}/checkpoints/last.npz"

    cal_cmd = [
        "xrfv2-edge-tal",
        "event-calibrate",
        "--config",
        str(args.config),
        "--adapter",
        str(args.adapter),
        "--data-root",
        str(args.data_root),
        "--checkpoint",
        checkpoint,
        "--profiles",
        str(args.profiles),
        "--metric-mode",
        "sample_presence",
        "--fp-hour-budget",
        str(float(args.fp_hour_budget)),
        "--thresholds",
        str(args.thresholds),
        "--cooldowns",
        str(args.cooldowns),
        "--seed",
        str(int(args.seed)),
        "--override",
        "eval.max_eval_samples=0",
        "--override",
        f"runtime.device={args.eval_device}",
    ]
    cal_out = _exec(cal_cmd)
    cal_run = extract_run_dir(cal_out)
    cal_metrics = json.loads(Path(cal_run, "metrics.json").read_text(encoding="utf-8"))
    best = cal_metrics["calibration"]["best_by_profile"]

    eval_cmds: dict[str, list[str]] = {}
    eval_runs: dict[str, str] = {}
    for profile_name in [p.strip() for p in str(args.profiles).split(",") if p.strip()]:
        row = best[profile_name]["best_row"]
        eval_cmd = [
            "xrfv2-edge-tal",
            "event-eval",
            "--config",
            str(args.config),
            "--adapter",
            str(args.adapter),
            "--data-root",
            str(args.data_root),
            "--checkpoint",
            checkpoint,
            "--profile",
            profile_name,
            "--profiles",
            profile_name,
            "--seed",
            str(int(args.seed)),
            "--override",
            "eval.max_eval_samples=0",
            "--override",
            f"eval.trigger.threshold={float(row['threshold'])}",
            "--override",
            f"eval.trigger.cooldown_s={float(row['cooldown_s'])}",
            "--override",
            f"runtime.device={args.eval_device}",
        ]
        eval_cmds[profile_name] = eval_cmd
        eval_runs[profile_name] = extract_run_dir(_exec(eval_cmd))

    profile_list = [item.strip() for item in str(args.profiles).split(",") if item.strip()]
    bench_cmds: dict[str, list[str]] = {}
    bench_runs: dict[str, str] = {}
    for profile_name in profile_list:
        bench_cmd = [
            "xrfv2-edge-tal",
            "benchmark",
            "--config",
            str(args.config),
            "--checkpoint",
            checkpoint,
            "--seed",
            str(int(args.seed)),
            "--profile",
            profile_name,
        ]
        bench_out = _exec(bench_cmd)
        bench_cmds[profile_name] = bench_cmd
        bench_runs[profile_name] = extract_run_dir(bench_out)

    e2e_cmds: dict[str, list[str]] = {}
    e2e_runs: dict[str, str] = {}
    if args.adapter == "xrfv2":
        for profile_name in profile_list:
            e2e_cmd = [
                "python",
                "scripts/benchmark_end_to_end.py",
                "--config",
                str(args.config),
                "--checkpoint",
                checkpoint,
                "--data-root",
                str(args.data_root),
                "--profile",
                profile_name,
            ]
            e2e_cmds[profile_name] = e2e_cmd
            e2e_runs[profile_name] = extract_run_dir(_exec(e2e_cmd))

    manifest = {
        "created_at_utc": datetime.utcnow().isoformat(timespec="seconds") + "Z",
        "git_commit": _git_head(),
        "config": str(args.config),
        "adapter": str(args.adapter),
        "data_root": str(args.data_root),
        "seed": int(args.seed),
        "train_profile": str(args.train_profile),
        "profiles": profile_list,
        "commands": {
            "train": train_cmd,
            "calibrate": cal_cmd,
            "eval": eval_cmds,
            "benchmark": bench_cmds,
            "benchmark_end_to_end": e2e_cmds,
        },
        "runs": {
            "train": train_run,
            "calibrate": cal_run,
            "eval": eval_runs,
            "benchmark": bench_runs,
            "benchmark_end_to_end": e2e_runs,
        },
        "checkpoint": checkpoint,
        "artifacts": {
            "train_metrics": f"{train_run}/metrics.json",
            "eval_metrics": {p: f"{r}/metrics.json" for p, r in eval_runs.items()},
            "calibration_metrics": f"{cal_run}/metrics.json",
            "calibration_grid": f"{cal_run}/calibration_grid.json",
            "calibration_report": f"{cal_run}/calibration_report.md",
            "benchmark": {
                profile_name: f"{run_dir}/benchmark.json"
                for profile_name, run_dir in bench_runs.items()
            },
        },
    }

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    # Mirror into the calibration run for full run-local traceability.
    repro_path = Path(cal_run) / "repro_manifest.json"
    repro_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    print(f"Repro manifest: {output_path}")
    print(f"Train run: {train_run}")
    for profile_name, run_dir in eval_runs.items():
        print(f"Eval run ({profile_name}): {run_dir}")
    print(f"Calibration run: {cal_run}")
    for profile_name, run_dir in bench_runs.items():
        print(f"Benchmark run ({profile_name}): {run_dir}")


if __name__ == "__main__":
    main()

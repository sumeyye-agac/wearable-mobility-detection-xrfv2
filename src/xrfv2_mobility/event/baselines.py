"""Model-free reference baselines for the event track.

Two baselines, reported next to the learned model:

- ``always_positive``: one trigger in every sample. It shows what
  ``sample_presence`` F1 looks like when the detector ignores the input.
- ``motion_std``: one score per sample, the raw (not normalized) standard
  deviation of the glasses gyro channels over the whole 30 s window. Its
  threshold is chosen on the calibration split under the FP/hour budget. It
  is a one-feature bar that a learned model should beat.
- ``energy_only``: the same glasses-IMU candidate generator the model uses,
  but each candidate is scored by its peak motion energy instead of by the
  model. Its threshold is chosen on the calibration split under the same
  FP/hour budget and then applied unchanged to the report split, so it shows
  how much the learned model adds on top of the candidate stage.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from xrfv2_mobility.artifacts import create_run_dir, write_metrics
from xrfv2_mobility.event.candidates import motion_energy_from_glasses
from xrfv2_mobility.event.eval_event import (
    _adapter_from_name,
    _hierarchical_candidates,
    _resolve_hierarchical_cfg,
    _resolve_label_source_modality,
    _resolve_positive_ids,
    _segment_end_seconds,
    _segment_start_seconds,
    _segments_for_sample,
    _select_modalities_for_profile,
    _sequence_duration_seconds,
)
from xrfv2_mobility.event.metrics import compute_event_metrics
from xrfv2_mobility.event.preprocess import (
    compute_global_stats,
    normalization_config,
    normalization_mode,
    normalize_modalities,
)


def _collect_split(
    adapter: Any,
    config: dict[str, Any],
    split: str,
    profile_name: str,
    positive_ids: set[int],
    max_samples: int,
    norm_stats: dict[str, Any] | None = None,
) -> dict[str, Any]:
    eval_cfg = config.get("eval", {})
    frame_time_s = float(eval_cfg.get("frame_time_s", 0.02))
    hierarchical_cfg = _resolve_hierarchical_cfg(config)
    source_modality = _resolve_label_source_modality(config)
    norm_enabled, norm_clip = normalization_config(config.get("data", {}))

    sample_ids = adapter.split_ids(split)
    if max_samples > 0:
        sample_ids = sample_ids[:max_samples]

    ground_truth: list[dict[str, Any]] = []
    candidates: list[dict[str, Any]] = []
    sample_mid_times: dict[str, float] = {}
    motion_std: dict[str, float] = {}
    duration_s = 0.0
    for sample_id in sample_ids:
        x, segments_raw, meta = adapter.get_sample(sample_id, split)
        segments = _segments_for_sample(
            adapter=adapter,
            sample_id=sample_id,
            split=split,
            fallback_segments=segments_raw,
            source_modality=source_modality,
        )
        x_sel = _select_modalities_for_profile(x, config=config, profile_name=profile_name)
        if "imu_gl" in x_sel and x_sel["imu_gl"].shape[1] >= 6:
            motion_std[sample_id] = float(np.std(x_sel["imu_gl"][:, 3:6]))
        x_sel = normalize_modalities(x_sel, enabled=norm_enabled, clip=norm_clip, stats=norm_stats)
        seq_len = int(next(iter(x_sel.values())).shape[0])
        for seg in segments:
            if int(seg["label"]) not in positive_ids:
                continue
            ground_truth.append(
                {
                    "sample_id": sample_id,
                    "start": _segment_start_seconds(
                        seg, seq_len=seq_len, frame_time_s=frame_time_s
                    ),
                    "end": _segment_end_seconds(seg, seq_len=seq_len, frame_time_s=frame_time_s),
                }
            )
        if "imu_gl" in x_sel:
            energy = motion_energy_from_glasses(x_sel["imu_gl"])
            for start, end in _hierarchical_candidates(
                x_profile=x_sel, frame_time_s=frame_time_s, hierarchical_cfg=hierarchical_cfg
            ):
                window = energy[start:end]
                if window.size == 0:
                    continue
                peak = int(start + int(np.argmax(window)))
                candidates.append(
                    {
                        "sample_id": sample_id,
                        "time": float(peak * frame_time_s),
                        "score": float(np.max(window)),
                    }
                )
        sample_mid_times[sample_id] = 0.5 * seq_len * frame_time_s
        duration_s += _sequence_duration_seconds(
            meta=meta, seq_len=seq_len, frame_time_s=frame_time_s
        )

    return {
        "split": split,
        "num_samples": len(sample_ids),
        "duration_s": duration_s,
        "ground_truth": ground_truth,
        "candidates": candidates,
        "sample_mid_times": sample_mid_times,
        "motion_std": motion_std,
    }


def _metrics(preds: list[dict[str, Any]], data: dict[str, Any], onset_tol: float) -> dict:
    return compute_event_metrics(
        predictions=preds,
        ground_truth=data["ground_truth"],
        duration_s=float(data["duration_s"]),
        onset_tolerance_s=onset_tol,
    )


def _energy_predictions(data: dict[str, Any], threshold: float) -> list[dict[str, Any]]:
    return [c for c in data["candidates"] if float(c["score"]) >= threshold]


def run_baselines(
    config: dict[str, Any],
    data_root: str,
    adapter_name: str = "dummy",
    seed: int = 42,
    output_dir: str = "runs",
    profile_name: str = "glasses_only",
    calibration_split: str | None = None,
    report_split: str | None = None,
    metric_mode: str = "sample_presence",
    fp_hour_budget: float = 10.0,
    num_thresholds: int = 60,
) -> Path:
    eval_cfg = config.get("eval", {})
    cal_split = calibration_split or str(eval_cfg.get("calibration_split", "val"))
    rep_split = report_split or str(eval_cfg.get("split", "test"))
    onset_tol = float(eval_cfg.get("onset_tolerance_s", 0.5))
    max_samples = int(eval_cfg.get("max_eval_samples", 0))

    adapter = _adapter_from_name(
        adapter_name=adapter_name, data_root=data_root, seed=seed, config=config
    )
    positive_ids = _resolve_positive_ids(
        config=config, adapter_name=adapter_name, data_root=data_root
    )
    norm_stats = None
    data_cfg = config.get("data", {})
    if normalization_config(data_cfg)[0] and normalization_mode(data_cfg) == "global":
        norm_stats = compute_global_stats(
            _select_modalities_for_profile(
                adapter.get_sample(sid, "train")[0], config=config, profile_name=profile_name
            )
            for sid in adapter.split_ids("train")
        )
    cal = _collect_split(
        adapter, config, cal_split, profile_name, positive_ids, max_samples, norm_stats
    )
    rep = _collect_split(
        adapter, config, rep_split, profile_name, positive_ids, max_samples, norm_stats
    )

    # Energy-only: sweep thresholds over quantiles of calibration-split scores.
    scores = np.array([float(c["score"]) for c in cal["candidates"]], dtype=np.float64)
    if scores.size:
        grid = sorted(set(np.quantile(scores, np.linspace(0.0, 1.0, num_thresholds)).tolist()))
    else:
        grid = [0.0]
    rows = []
    for thr in grid:
        m = _metrics(_energy_predictions(cal, thr), cal, onset_tol)
        rows.append({"threshold": float(thr), metric_mode: m[metric_mode]})
    feasible = [r for r in rows if float(r[metric_mode]["fp_per_hour"]) <= fp_hour_budget]
    pool = feasible if feasible else rows
    best = max(
        pool, key=lambda r: (float(r[metric_mode]["f1"]), -float(r[metric_mode]["fp_per_hour"]))
    )
    energy_thr = float(best["threshold"])

    def _motion_preds(data: dict[str, Any], thr: float) -> list[dict[str, Any]]:
        return [
            {"sample_id": sid, "time": data["sample_mid_times"][sid], "score": v}
            for sid, v in data["motion_std"].items()
            if v >= thr
        ]

    m_scores = np.array(list(cal["motion_std"].values()), dtype=np.float64)
    m_grid = (
        sorted(set(np.quantile(m_scores, np.linspace(0.0, 1.0, 200)).tolist()))
        if m_scores.size
        else [0.0]
    )
    m_rows = []
    for thr in m_grid:
        m = _metrics(_motion_preds(cal, thr), cal, onset_tol)
        m_rows.append({"threshold": float(thr), metric_mode: m[metric_mode]})
    m_feasible = [r for r in m_rows if float(r[metric_mode]["fp_per_hour"]) <= fp_hour_budget]
    m_best = max(
        m_feasible or m_rows,
        key=lambda r: (float(r[metric_mode]["f1"]), -float(r[metric_mode]["fp_per_hour"])),
    )

    always_preds = [
        {"sample_id": sid, "time": t, "score": 1.0} for sid, t in rep["sample_mid_times"].items()
    ]
    report = {
        "always_positive": _metrics(always_preds, rep, onset_tol),
        "energy_only": _metrics(_energy_predictions(rep, energy_thr), rep, onset_tol),
        "motion_std": _metrics(_motion_preds(rep, float(m_best["threshold"])), rep, onset_tol),
        "energy_only_all_candidates": _metrics(rep["candidates"], rep, onset_tol),
    }

    run_dir = create_run_dir(
        base_dir=output_dir, config_dict=config, command_str="scripts/run_baselines.py"
    )
    payload = {
        "task": "event_baselines",
        "profile": profile_name,
        "metric_mode": metric_mode,
        "fp_hour_budget": fp_hour_budget,
        "calibration_split": cal_split,
        "report_split": rep_split,
        "num_samples": {cal_split: cal["num_samples"], rep_split: rep["num_samples"]},
        "positive_samples": {
            cal_split: len({g["sample_id"] for g in cal["ground_truth"]}),
            rep_split: len({g["sample_id"] for g in rep["ground_truth"]}),
        },
        "energy_only": {
            "threshold": energy_thr,
            "budget_met_on_calibration": bool(feasible),
            "calibration_row": best,
        },
        "motion_std": {
            "threshold": float(m_best["threshold"]),
            "budget_met_on_calibration": bool(m_feasible),
            "calibration_row": m_best,
        },
        "report": report,
    }
    write_metrics(run_dir, payload)
    (run_dir / "energy_calibration_grid.json").write_text(
        json.dumps(rows, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return run_dir


__all__ = ["run_baselines"]

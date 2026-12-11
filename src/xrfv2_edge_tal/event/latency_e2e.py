"""End-to-end CPU timing of the deployed event pipeline.

`benchmark.py` times one model forward on random input. This module times
what a device would actually run for one 30 s sample: per-sample
normalization, glasses-energy candidate generation, the model on every
candidate window, candidate scoring and trigger filtering. It uses real
samples from a data split, so the number of candidate windows (and with it
the cost) follows the data.

It measures host CPU time in Python/PyTorch eager mode. It is not an
on-device (phone, glasses or MCU) measurement.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np

from xrfv2_edge_tal.artifacts import create_run_dir, write_metrics
from xrfv2_edge_tal.benchmark import _build_model_from_checkpoint, _count_params
from xrfv2_edge_tal.checkpoint import load_checkpoint
from xrfv2_edge_tal.event.eval_event import (
    _adapter_from_name,
    _candidate_frame,
    _candidate_score,
    _hierarchical_candidates,
    _resolve_hierarchical_cfg,
    _select_modalities_for_profile,
    _slice_or_pad_window,
    _window_frames,
)
from xrfv2_edge_tal.event.preprocess import normalization_config, normalize_modalities
from xrfv2_edge_tal.event.trigger import filter_trigger_candidates


def _pipeline(
    x_raw: dict[str, np.ndarray],
    model: Any,
    config: dict[str, Any],
    profile_name: str,
    threshold: float,
    cooldown_s: float,
    norm_stats: dict[str, Any] | None = None,
) -> tuple[int, int]:
    eval_cfg = config.get("eval", {})
    frame_time_s = float(eval_cfg.get("frame_time_s", 0.02))
    hcfg = _resolve_hierarchical_cfg(config)
    norm_enabled, norm_clip = normalization_config(config.get("data", {}))

    x_sel = _select_modalities_for_profile(x_raw, config=config, profile_name=profile_name)
    x_sel = normalize_modalities(x_sel, enabled=norm_enabled, clip=norm_clip, stats=norm_stats)
    candidates = _hierarchical_candidates(
        x_profile=x_sel, frame_time_s=frame_time_s, hierarchical_cfg=hcfg
    )
    w_frames = _window_frames(float(hcfg["window_len_s"]), frame_time_s)
    scored = []
    for start, end in candidates:
        x_window = {k: _slice_or_pad_window(a, start, end, w_frames) for k, a in x_sel.items()}
        pos = np.asarray(model.predict_proba(x_window)[:, 1], dtype=np.float32)
        frame_idx = _candidate_frame(
            start_frame=int(start), pos_probs=pos, trigger_time=str(hcfg["trigger_time"])
        )
        scored.append(
            {
                "time": float(frame_idx * frame_time_s),
                "score": _candidate_score(pos_probs=pos, score_mode=str(hcfg["score_mode"])),
                "frame": int(frame_idx),
            }
        )
    triggers = filter_trigger_candidates(
        candidates=scored, threshold=threshold, cooldown_s=cooldown_s, hysteresis=False
    )
    return len(candidates), len(triggers)


def benchmark_end_to_end(
    checkpoint: str,
    config: dict[str, Any],
    data_root: str,
    adapter_name: str = "xrfv2",
    profile_name: str = "earbuds_glasses",
    split: str = "val",
    num_samples: int = 100,
    warmup: int = 10,
    seed: int = 42,
    output_dir: str = "runs",
) -> Path:
    state, metadata = load_checkpoint(checkpoint)
    model = _build_model_from_checkpoint(state=state, metadata=metadata, seed=seed)
    op = config.get("deployment", {}).get("operating_points", {}).get(profile_name, {})
    threshold = float(op.get("threshold", config["eval"]["trigger"]["threshold"]))
    cooldown_s = float(op.get("cooldown_s", 0.0))

    adapter = _adapter_from_name(
        adapter_name=adapter_name, data_root=data_root, seed=seed, config=config
    )
    ids = adapter.split_ids(split)
    rng = np.random.default_rng(seed)
    pick = rng.choice(len(ids), size=min(num_samples + warmup, len(ids)), replace=False)
    samples = [adapter.get_sample(ids[int(i)], split)[0] for i in pick]

    for x in samples[:warmup]:
        _pipeline(x, model, config, profile_name, threshold, cooldown_s, metadata.get("norm_stats"))
    times_ms: list[float] = []
    n_cands: list[int] = []
    for x in samples[warmup:]:
        t0 = time.perf_counter()
        n_c, _ = _pipeline(
            x, model, config, profile_name, threshold, cooldown_s, metadata.get("norm_stats")
        )
        times_ms.append((time.perf_counter() - t0) * 1000.0)
        n_cands.append(n_c)

    arr = np.asarray(times_ms)
    payload = {
        "what": "end-to-end per 30 s sample: normalize + candidates + model on candidates "
        "+ trigger filter; host CPU, PyTorch eager; not on-device",
        "profile": profile_name,
        "split": split,
        "num_samples": int(arr.size),
        "warmup": warmup,
        "params": _count_params(state),
        "candidates_per_sample": {
            "mean": float(np.mean(n_cands)),
            "p50": float(np.median(n_cands)),
            "max": int(np.max(n_cands)),
        },
        "latency_ms_per_sample": {
            "p50": float(np.percentile(arr, 50)),
            "p90": float(np.percentile(arr, 90)),
            "p95": float(np.percentile(arr, 95)),
            "mean": float(np.mean(arr)),
            "max": float(np.max(arr)),
        },
    }
    run_dir = create_run_dir(
        base_dir=output_dir, config_dict=config, command_str="scripts/benchmark_end_to_end.py"
    )
    write_metrics(run_dir, payload)
    return run_dir


__all__ = ["benchmark_end_to_end"]

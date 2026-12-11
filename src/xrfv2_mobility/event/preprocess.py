"""Preprocessing helpers for event pipelines."""

from __future__ import annotations

from typing import Any

import numpy as np


def normalize_modalities(
    x_dict: dict[str, np.ndarray],
    enabled: bool = True,
    eps: float = 1e-6,
    clip: float | None = None,
    stats: dict[str, dict[str, list[float]]] | None = None,
) -> dict[str, np.ndarray]:
    """Per-modality feature normalization over time.

    Without `stats`, each sample is scaled by its own mean and std
    (per-sample). With `stats` ({key: {"mean": [...], "std": [...]}}, from
    `compute_global_stats` on the train split), every sample uses the same
    scale, so the absolute motion level is kept.
    """
    if not enabled:
        return {k: np.asarray(v, dtype=np.float32) for k, v in x_dict.items()}

    out: dict[str, np.ndarray] = {}
    for key, value in x_dict.items():
        arr = np.asarray(value, dtype=np.float32)
        if arr.ndim != 2:
            raise ValueError(f"Expected modality tensor [T, D] for '{key}', got {arr.shape}")
        if stats is not None:
            if key not in stats:
                raise KeyError(f"No global normalization stats for modality '{key}'")
            mean = np.asarray(stats[key]["mean"], dtype=np.float32).reshape(1, -1)
            std = np.asarray(stats[key]["std"], dtype=np.float32).reshape(1, -1)
            if mean.shape[1] != arr.shape[1]:
                raise ValueError(
                    f"Global stats for '{key}' have {mean.shape[1]} channels, data has {arr.shape[1]}"
                )
        else:
            mean = np.mean(arr, axis=0, keepdims=True)
            std = np.std(arr, axis=0, keepdims=True)
        z = (arr - mean) / np.maximum(std, eps)
        if clip is not None and clip > 0:
            z = np.clip(z, -float(clip), float(clip))
        out[key] = z.astype(np.float32, copy=False)
    return out


def normalization_config(data_cfg: dict[str, Any]) -> tuple[bool, float | None]:
    enabled = bool(data_cfg.get("normalize_per_sample", True))
    clip_raw = data_cfg.get("normalize_clip", None)
    clip = float(clip_raw) if clip_raw is not None else None
    return enabled, clip


def normalization_mode(data_cfg: dict[str, Any]) -> str:
    """`per_sample` (default, old behaviour) or `global` (train-split stats)."""
    mode = str(data_cfg.get("normalization", "per_sample"))
    if mode not in {"per_sample", "global"}:
        raise ValueError(f"data.normalization must be per_sample or global, got {mode}")
    return mode


def compute_global_stats(
    samples: Any,
) -> dict[str, dict[str, list[float]]]:
    """Channel mean/std per modality over all frames of the given samples.

    `samples` yields dicts {modality: [T, D] array}. Use only training data.
    """
    sums: dict[str, np.ndarray] = {}
    sq: dict[str, np.ndarray] = {}
    counts: dict[str, int] = {}
    for x in samples:
        for key, value in x.items():
            arr = np.asarray(value, dtype=np.float64)
            if key not in sums:
                sums[key] = np.zeros(arr.shape[1])
                sq[key] = np.zeros(arr.shape[1])
                counts[key] = 0
            sums[key] += arr.sum(axis=0)
            sq[key] += (arr * arr).sum(axis=0)
            counts[key] += arr.shape[0]
    out: dict[str, dict[str, list[float]]] = {}
    for key, total in sums.items():
        n = max(1, counts[key])
        mean = total / n
        var = np.maximum(sq[key] / n - mean * mean, 0.0)
        out[key] = {"mean": mean.tolist(), "std": np.sqrt(var).tolist()}
    return out


__all__ = [
    "compute_global_stats",
    "normalization_config",
    "normalization_mode",
    "normalize_modalities",
]

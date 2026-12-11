"""Hand-made features over one whole 30 s sample.

The task asks one question per 30 s sample, so these features look at the
whole sample at once. They use the raw signal (no normalization), because the
motion level is the main signal.

Each modality has 6 channels. They are read as two groups of 3 axes:
channels 0-2 and 3-5. For the glasses IMU the code elsewhere treats 0-2 as
accelerometer and 3-5 as gyroscope. This mapping is not checked against the
dataset paper, so feature names use `g0` and `g1`, not `acc` and `gyro`.
"""

from __future__ import annotations

import numpy as np

GROUP_FEATURES = [
    "mag_mean",
    "mag_std",
    "mag_p10",
    "mag_p90",
    "mag_max",
    "mag_mean_abs_diff",
    "ax0_mean",
    "ax1_mean",
    "ax2_mean",
    "ax0_std",
    "ax1_std",
    "ax2_std",
    "posture_shift",
    "gait_band_frac",
    "dom_freq_hz",
]


def _group_features(x: np.ndarray, fs: float) -> list[float]:
    """Features for one [T, 3] group."""
    mag = np.sqrt(np.sum(x * x, axis=1))
    t = x.shape[0]
    third = max(1, t // 3)
    posture = float(np.linalg.norm(x[-third:].mean(axis=0) - x[:third].mean(axis=0)))

    m = mag - mag.mean()
    spec = np.abs(np.fft.rfft(m)) ** 2
    freqs = np.fft.rfftfreq(t, d=1.0 / fs)
    total = float(spec[(freqs >= 0.1)].sum()) + 1e-12
    gait = float(spec[(freqs >= 0.5) & (freqs <= 3.0)].sum()) / total
    band = (freqs >= 0.3) & (freqs <= 5.0)
    dom = float(freqs[band][np.argmax(spec[band])]) if band.any() else 0.0

    return [
        float(mag.mean()),
        float(mag.std()),
        float(np.percentile(mag, 10)),
        float(np.percentile(mag, 90)),
        float(mag.max()),
        float(np.mean(np.abs(np.diff(mag)))) if t > 1 else 0.0,
        *[float(v) for v in x.mean(axis=0)],
        *[float(v) for v in x.std(axis=0)],
        posture,
        gait,
        dom,
    ]


def sample_features(x_profile: dict[str, np.ndarray], fs: float) -> tuple[np.ndarray, list[str]]:
    """Feature vector and names for one sample, modalities in sorted order."""
    values: list[float] = []
    names: list[str] = []
    for key in sorted(x_profile):
        arr = np.asarray(x_profile[key], dtype=np.float64)
        if arr.ndim != 2 or arr.shape[1] < 6:
            raise ValueError(f"Expected [T, >=6] for '{key}', got {arr.shape}")
        for g, sl in enumerate((slice(0, 3), slice(3, 6))):
            values.extend(_group_features(arr[:, sl], fs))
            names.extend(f"{key}.g{g}.{n}" for n in GROUP_FEATURES)
    return np.asarray(values, dtype=np.float64), names


COMPACT_FEATURES = [
    "motion",  # std of the g1 magnitude: how much it moves
    "jerk",  # mean |difference| of the g1 magnitude between frames: how sharp
    "gait",  # share of g0 magnitude power in 0.5-3 Hz: walking rhythm
    "posture_shift",  # g0 mean at the end minus at the start: standing up / lying down
    "orient_ax0",  # g0 mean per axis: where gravity points, so how the head is held
    "orient_ax1",
    "orient_ax2",
    "level_g0",  # mean g0 magnitude
    "level_g1",  # mean g1 magnitude
]


def compact_features(x_profile: dict[str, np.ndarray], fs: float) -> tuple[np.ndarray, list[str]]:
    """Nine features per modality, each with a clear meaning.

    g0 = channels 0-2, g1 = channels 3-5 (for the glasses IMU these are
    treated as accelerometer and gyroscope elsewhere in the code).
    """
    values: list[float] = []
    names: list[str] = []
    for key in sorted(x_profile):
        arr = np.asarray(x_profile[key], dtype=np.float64)
        if arr.ndim != 2 or arr.shape[1] < 6:
            raise ValueError(f"Expected [T, >=6] for '{key}', got {arr.shape}")
        g0, g1 = arr[:, 0:3], arr[:, 3:6]
        mag0 = np.sqrt(np.sum(g0 * g0, axis=1))
        mag1 = np.sqrt(np.sum(g1 * g1, axis=1))
        t = arr.shape[0]
        third = max(1, t // 3)

        m = mag0 - mag0.mean()
        spec = np.abs(np.fft.rfft(m)) ** 2
        freqs = np.fft.rfftfreq(t, d=1.0 / fs)
        gait = float(spec[(freqs >= 0.5) & (freqs <= 3.0)].sum()) / (
            float(spec[freqs >= 0.1].sum()) + 1e-12
        )
        values.extend(
            [
                float(mag1.std()),
                float(np.mean(np.abs(np.diff(mag1)))) if t > 1 else 0.0,
                gait,
                float(np.linalg.norm(g0[-third:].mean(0) - g0[:third].mean(0))),
                *[float(v) for v in g0.mean(0)],
                float(mag0.mean()),
                float(mag1.mean()),
            ]
        )
        names.extend(f"{key}.{n}" for n in COMPACT_FEATURES)
    return np.asarray(values, dtype=np.float64), names


__all__ = ["COMPACT_FEATURES", "GROUP_FEATURES", "compact_features", "sample_features"]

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


__all__ = ["GROUP_FEATURES", "sample_features"]

"""Hand-made features over one whole 30 s sample.

The task asks one question per 30 s sample, so these features look at the
whole sample at once. They use the raw signal (no normalization), because the
motion level is the main signal.

Each modality has 6 channels, read as two groups of 3 axes:

- channels 0-2: accelerometer (`acc`)
- channels 3-5: gyroscope (`gyro`)

Checked against the official XRF V2 loader and the data itself:
for the glasses IMU (receiver 0 of `imu`), `acc` includes gravity (magnitude
about 1 g at rest) and `gyro` is in deg/s. For the AirPods, the adapter keeps
user acceleration (gravity removed) and rotation rate, so AirPods `acc` axis
means do not show head orientation; only the glasses `acc` means do.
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
            group = "acc" if g == 0 else "gyro"
            names.extend(f"{key}.{group}.{n}" for n in GROUP_FEATURES)
    return np.asarray(values, dtype=np.float64), names


COMPACT_FEATURES = [
    "gyro_std",  # std of the gyro magnitude: how much it turns
    "gyro_jerk",  # mean frame-to-frame change of the gyro magnitude: how sharp
    "acc_gait",  # share of acc magnitude power in 0.5-3 Hz: walking rhythm
    "acc_shift",  # acc mean at the end minus at the start: posture change
    "acc_mean_x",  # acc mean per axis: for the glasses, where gravity points
    "acc_mean_y",
    "acc_mean_z",
    "acc_level",  # mean acc magnitude
    "gyro_level",  # mean gyro magnitude
]


def compact_features(x_profile: dict[str, np.ndarray], fs: float) -> tuple[np.ndarray, list[str]]:
    """Nine features per modality, each with a clear meaning (see COMPACT_FEATURES)."""
    values: list[float] = []
    names: list[str] = []
    for key in sorted(x_profile):
        arr = np.asarray(x_profile[key], dtype=np.float64)
        if arr.ndim != 2 or arr.shape[1] < 6:
            raise ValueError(f"Expected [T, >=6] for '{key}', got {arr.shape}")
        acc, gyro = arr[:, 0:3], arr[:, 3:6]
        acc_mag = np.sqrt(np.sum(acc * acc, axis=1))
        gyro_mag = np.sqrt(np.sum(gyro * gyro, axis=1))
        t = arr.shape[0]
        third = max(1, t // 3)

        m = acc_mag - acc_mag.mean()
        spec = np.abs(np.fft.rfft(m)) ** 2
        freqs = np.fft.rfftfreq(t, d=1.0 / fs)
        gait = float(spec[(freqs >= 0.5) & (freqs <= 3.0)].sum()) / (
            float(spec[freqs >= 0.1].sum()) + 1e-12
        )
        values.extend(
            [
                float(gyro_mag.std()),
                float(np.mean(np.abs(np.diff(gyro_mag)))) if t > 1 else 0.0,
                gait,
                float(np.linalg.norm(acc[-third:].mean(0) - acc[:third].mean(0))),
                *[float(v) for v in acc.mean(0)],
                float(acc_mag.mean()),
                float(gyro_mag.mean()),
            ]
        )
        names.extend(f"{key}.{n}" for n in COMPACT_FEATURES)
    return np.asarray(values, dtype=np.float64), names


__all__ = ["COMPACT_FEATURES", "GROUP_FEATURES", "compact_features", "sample_features"]

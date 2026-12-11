from __future__ import annotations

import json
from pathlib import Path

import h5py
import numpy as np

from xrfv2_mobility.config import load_yaml_config
from xrfv2_mobility.event.baselines import run_baselines

CONFIG = Path(__file__).resolve().parents[1] / "configs" / "event_presence_mobility.yaml"


def _write_dir(root: Path) -> None:
    root.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    n, t = 8, 256
    imu = rng.normal(0.0, 0.1, size=(n, t, 5, 6)).astype(np.float32)
    imu[:, 100:160, 0, 3:6] += 3.0  # a clear glasses-gyro burst in every sample
    with h5py.File(root / "train_data.h5", "w") as f:
        f.create_dataset("imu", data=imu)
        f.create_dataset("airpods", data=rng.normal(size=(n, t, 9)).astype(np.float32))
    names = [f"{i // 2}_1_{i}.h5_0" for i in range(n)]
    label = {
        "imu": {str(i): ([[0.39, 0.62, 24]] if i % 2 == 0 else []) for i in range(n)},
        "imu_file_names": {str(i): name for i, name in enumerate(names)},
    }
    (root / "train_label.json").write_text(json.dumps(label), encoding="utf-8")
    (root / "info.json").write_text(
        json.dumps({"modality_list": ["imu", "airpods"]}), encoding="utf-8"
    )


def test_baselines_report_always_positive_and_energy(tmp_path: Path) -> None:
    root = tmp_path / "xrfv2"
    _write_dir(root)
    cfg = load_yaml_config(CONFIG)
    cfg["data"]["participant_split"] = {"val_participants": ["1"], "test_participants": ["2"]}
    cfg["eval"]["max_eval_samples"] = 0

    run_dir = run_baselines(
        config=cfg,
        data_root=str(root),
        adapter_name="xrfv2",
        output_dir=str(tmp_path / "runs"),
        fp_hour_budget=1e9,
    )
    payload = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))

    assert payload["calibration_split"] == "val"
    assert payload["report_split"] == "test"
    always = payload["report"]["always_positive"]["sample_presence"]
    assert always["recall"] == 1.0
    assert always["precision"] == 0.5
    assert "motion_std" in payload["report"]
    energy = payload["report"]["energy_only"]["sample_presence"]
    assert energy["tp"] + energy["fn"] == 1


def test_global_stats_keep_amplitude_differences() -> None:
    from xrfv2_mobility.event.preprocess import compute_global_stats, normalize_modalities

    quiet = {"m": np.random.default_rng(1).normal(0.0, 0.1, size=(100, 3))}
    loud = {"m": np.random.default_rng(2).normal(0.0, 2.0, size=(100, 3))}
    stats = compute_global_stats([quiet, loud])
    zq = normalize_modalities(quiet, stats=stats)["m"]
    zl = normalize_modalities(loud, stats=stats)["m"]
    assert float(np.std(zl)) > 5 * float(np.std(zq))
    # per-sample normalization makes both look the same
    pq = normalize_modalities(quiet)["m"]
    pl = normalize_modalities(loud)["m"]
    assert abs(float(np.std(pq)) - float(np.std(pl))) < 0.05


def test_sample_features_shape_and_motion_signal() -> None:
    from xrfv2_mobility.event.features import GROUP_FEATURES, sample_features

    rng = np.random.default_rng(0)
    quiet = {"imu_gl": rng.normal(0.0, 0.1, size=(2048, 6))}
    loud = {"imu_gl": rng.normal(0.0, 2.0, size=(2048, 6))}
    fq, names = sample_features(quiet, fs=2048 / 30)
    fl, _ = sample_features(loud, fs=2048 / 30)
    assert fq.shape == (2 * len(GROUP_FEATURES),)
    assert len(names) == fq.shape[0]
    i = names.index("imu_gl.gyro.mag_std")
    assert fl[i] > 10 * fq[i]


def test_compact_features_have_clear_names() -> None:
    from xrfv2_mobility.event.features import COMPACT_FEATURES, compact_features

    x = {"imu_gl": np.random.default_rng(0).normal(size=(2048, 6))}
    values, names = compact_features(x, fs=2048 / 30)
    assert values.shape == (len(COMPACT_FEATURES),)
    assert names[0] == "imu_gl.gyro_std"


def test_choose_threshold_respects_budget() -> None:
    from xrfv2_mobility.event.feature_model import _choose_threshold

    y = np.array([1, 1, 1, 0, 0, 0, 0, 0])
    s = np.array([0.9, 0.8, 0.4, 0.7, 0.3, 0.2, 0.1, 0.05])
    thr, met, row = _choose_threshold(y, s, hours=1.0, budget=0.5)
    assert met and row["fp"] == 0
    assert thr > 0.7

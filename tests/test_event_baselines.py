from __future__ import annotations

import json
from pathlib import Path

import h5py
import numpy as np

from xrfv2_edge_tal.config import load_yaml_config
from xrfv2_edge_tal.event.baselines import run_baselines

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
    energy = payload["report"]["energy_only"]["sample_presence"]
    assert energy["tp"] + energy["fn"] == 1

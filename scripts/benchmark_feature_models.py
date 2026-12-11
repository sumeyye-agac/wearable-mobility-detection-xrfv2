#!/usr/bin/env python3
"""Time the feature models on the host CPU: features + model, one 30 s sample at a time.

Reports model size (pickled bytes) and per-sample latency (p50/p95) for
logistic regression and gradient boosting, with the compact and full feature
sets. Host CPU in Python, not an on-device measurement.
Needs scikit-learn: pip install -e ".[features]"
"""

from __future__ import annotations

import argparse
import pickle
import time

import numpy as np

from xrfv2_mobility.artifacts import create_run_dir, write_metrics
from xrfv2_mobility.config import load_yaml_config
from xrfv2_mobility.event.eval_event import (
    _adapter_from_name,
    _resolve_positive_ids,
    _select_modalities_for_profile,
)
from xrfv2_mobility.event.feature_model import _split_matrix
from xrfv2_mobility.event.features import compact_features, sample_features


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default="configs/event_presence_mobility.yaml")
    p.add_argument("--data-root", default="data/raw/xrfv2_kaggle")
    p.add_argument("--profile", default="earbuds_glasses")
    p.add_argument("--num-samples", type=int, default=200)
    p.add_argument("--output-dir", default="runs")
    a = p.parse_args()

    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    cfg = load_yaml_config(a.config)
    fs = 1.0 / float(cfg["eval"]["frame_time_s"])
    adapter = _adapter_from_name("xrfv2", a.data_root, 42, config=cfg)
    pos = _resolve_positive_ids(config=cfg, adapter_name="xrfv2", data_root=a.data_root)
    ids = adapter.split_ids("val")
    rng = np.random.default_rng(42)
    pick = rng.choice(len(ids), size=min(a.num_samples, len(ids)), replace=False)
    raw = [
        _select_modalities_for_profile(
            adapter.get_sample(ids[int(i)], "val")[0], config=cfg, profile_name=a.profile
        )
        for i in pick
    ]

    out = {}
    for fset, extract in (("compact", compact_features), ("full", sample_features)):
        x_tr, y_tr, _, names = _split_matrix(adapter, cfg, "train", a.profile, pos, fs, fset)
        models = {
            "logreg": make_pipeline(
                StandardScaler(), LogisticRegression(max_iter=2000, random_state=42)
            ),
            "gboost": HistGradientBoostingClassifier(
                max_iter=200, learning_rate=0.05, max_leaf_nodes=15, random_state=42
            ),
        }
        feat_ms = []
        for x in raw:
            t0 = time.perf_counter()
            extract(x, fs)
            feat_ms.append((time.perf_counter() - t0) * 1000)
        for name, model in models.items():
            model.fit(x_tr, y_tr)
            total_ms = []
            for x in raw:
                t0 = time.perf_counter()
                f, _ = extract(x, fs)
                model.predict_proba(f.reshape(1, -1))
                total_ms.append((time.perf_counter() - t0) * 1000)
            out[f"{fset}.{name}"] = {
                "num_features": len(names),
                "model_bytes": len(pickle.dumps(model)),
                "features_ms": {
                    "p50": float(np.percentile(feat_ms, 50)),
                    "p95": float(np.percentile(feat_ms, 95)),
                },
                "features_plus_model_ms": {
                    "p50": float(np.percentile(total_ms, 50)),
                    "p95": float(np.percentile(total_ms, 95)),
                },
            }
    run_dir = create_run_dir(
        base_dir=a.output_dir, config_dict=cfg, command_str="scripts/benchmark_feature_models.py"
    )
    write_metrics(
        run_dir,
        {
            "what": "features + model per 30 s sample, host CPU, Python, not on-device",
            "profile": a.profile,
            "num_samples": len(raw),
            "results": out,
        },
    )
    print(f"Feature benchmark run dir: {run_dir}")


if __name__ == "__main__":
    main()

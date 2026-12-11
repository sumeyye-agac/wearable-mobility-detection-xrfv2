#!/usr/bin/env python3
"""Threshold-free check of a checkpoint on one split.

For each sample it takes the max candidate score (the score that decides
`sample_presence`) and reports sample-level ROC AUC, the best F1 over all
thresholds and the best F1 with FP/hour <= 10. AUC near 0.5 means the scores
do not separate positive from negative samples.

usage: python scripts/sample_auc.py <checkpoint> <frame_time_s> <split> <max_samples> [profile]
max_samples <= 0 uses the whole split.
"""

import json
import sys

import numpy as np
import yaml

from xrfv2_edge_tal.benchmark import _build_model_from_checkpoint
from xrfv2_edge_tal.checkpoint import load_checkpoint
from xrfv2_edge_tal.event.eval_event import (
    _adapter_from_name,
    _candidate_score,
    _hierarchical_candidates,
    _resolve_hierarchical_cfg,
    _select_modalities_for_profile,
    _slice_or_pad_window,
    _window_frames,
)
from xrfv2_edge_tal.event.preprocess import normalization_config, normalize_modalities

ck, ft, split, n = sys.argv[1], float(sys.argv[2]), sys.argv[3], int(sys.argv[4])
profile = sys.argv[5] if len(sys.argv) > 5 else "earbuds_glasses"
cfg = yaml.safe_load(open("configs/event_presence_mobility.yaml"))
cfg["eval"]["frame_time_s"] = ft
state, md = load_checkpoint(ck)
md["device"] = "cpu"  # checkpoints trained on MPS/CUDA also load on CPU
model = _build_model_from_checkpoint(state, md, 42)
ad = _adapter_from_name("xrfv2", "data/raw/xrfv2_kaggle", 42, config=cfg)
ids = ad.split_ids(split)
rng = np.random.default_rng(0)
if 0 < n < len(ids):
    ids = [ids[i] for i in sorted(rng.choice(len(ids), size=n, replace=False))]
h = _resolve_hierarchical_cfg(cfg)
ne, nc = normalization_config(cfg["data"])
w = _window_frames(float(h["window_len_s"]), ft)
y, s = [], []
for sid in ids:
    x, _, _ = ad.get_sample(sid, split)
    segs = ad.get_segments(sid, split, "imu")
    y.append(int(any(int(g["label"]) in (24, 26, 27) for g in segs)))
    xs = normalize_modalities(
        _select_modalities_for_profile(x, cfg, profile),
        enabled=ne,
        clip=nc,
        stats=md.get("norm_stats"),
    )
    best = 0.0
    for a, b in _hierarchical_candidates(xs, ft, h):
        xw = {k: _slice_or_pad_window(v, a, b, w) for k, v in xs.items()}
        p = model.predict_proba(xw)[:, 1]
        best = max(best, _candidate_score(p, str(h["score_mode"])))
    s.append(best)
y, s = np.array(y), np.array(s)
order = np.argsort(-s)
ys = y[order]
tp = np.cumsum(ys)
fp = np.cumsum(1 - ys)
P = ys.sum()
N = len(ys) - P
auc = float(np.trapezoid(np.r_[0, tp / P], np.r_[0, fp / N]))
hours = len(ys) * 30 / 3600
f1 = 2 * tp / (tp + fp + P)
ok = fp / hours <= 10
print(
    json.dumps(
        {
            "checkpoint": ck,
            "profile": profile,
            "ft": ft,
            "split": split,
            "n": len(ys),
            "auc": round(auc, 4),
            "best_f1_any": round(float(f1.max()), 4),
            "best_f1_fp10": round(float(f1[ok].max()) if ok.any() else 0.0, 4),
            "score_p50_pos": round(float(np.median(s[y == 1])), 3),
            "score_p50_neg": round(float(np.median(s[y == 0])), 3),
        }
    )
)

"""Feature-based sample classifiers for the event track.

One decision per 30 s sample, from hand-made features of the whole sample
(see `features.py`). Two models: logistic regression and a small gradient
boosting model. Each threshold is chosen on the calibration split under the
FP/hour budget and then applied once to the report split. The motion-std
baseline is computed on the same samples for a direct comparison.

Needs scikit-learn (`pip install -e ".[features]"`).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from xrfv2_mobility.artifacts import create_run_dir, write_metrics
from xrfv2_mobility.event.eval_event import (
    _adapter_from_name,
    _resolve_label_source_modality,
    _resolve_positive_ids,
    _segments_for_sample,
    _select_modalities_for_profile,
)
from xrfv2_mobility.event.features import compact_features, sample_features


def _split_matrix(
    adapter: Any,
    config: dict[str, Any],
    split: str,
    profile_name: str,
    positive_ids: set[int],
    fs: float,
    feature_set: str = "full",
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    source_modality = _resolve_label_source_modality(config)
    feats, labels, motion = [], [], []
    names: list[str] = []
    for sid in adapter.split_ids(split):
        x, segments_raw, _ = adapter.get_sample(sid, split)
        segments = _segments_for_sample(
            adapter=adapter,
            sample_id=sid,
            split=split,
            fallback_segments=segments_raw,
            source_modality=source_modality,
        )
        x_sel = _select_modalities_for_profile(x, config=config, profile_name=profile_name)
        extract = compact_features if feature_set == "compact" else sample_features
        f, names = extract(x_sel, fs)
        feats.append(f)
        labels.append(int(any(int(s["label"]) in positive_ids for s in segments)))
        motion.append(float(np.std(np.asarray(x_sel["imu_gl"])[:, 3:6])))
    return np.vstack(feats), np.asarray(labels), np.asarray(motion), names


def _presence_metrics(
    y: np.ndarray, score: np.ndarray, thr: float, hours: float
) -> dict[str, float]:
    pred = score >= thr
    tp = int(np.sum(pred & (y == 1)))
    fp = int(np.sum(pred & (y == 0)))
    fn = int(np.sum(~pred & (y == 1)))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "f1": f1,
        "precision": precision,
        "recall": recall,
        "fp_per_hour": fp / hours,
        "tp": tp,
        "fp": fp,
        "fn": fn,
    }


def _auc(y: np.ndarray, s: np.ndarray) -> float:
    order = np.argsort(-s, kind="stable")
    ys = y[order]
    tp = np.cumsum(ys)
    fp = np.cumsum(1 - ys)
    p, n = ys.sum(), len(ys) - ys.sum()
    return float(np.trapezoid(np.r_[0, tp / p], np.r_[0, fp / n]))


def _choose_threshold(
    y: np.ndarray, s: np.ndarray, hours: float, budget: float
) -> tuple[float, bool, dict[str, float]]:
    grid = np.unique(np.quantile(s, np.linspace(0.0, 1.0, 400)))
    rows = [(float(t), _presence_metrics(y, s, float(t), hours)) for t in grid]
    ok = [r for r in rows if r[1]["fp_per_hour"] <= budget]
    pool = ok or rows
    thr, m = max(pool, key=lambda r: (r[1]["f1"], -r[1]["fp_per_hour"]))
    return thr, bool(ok), m


def run_feature_models(
    config: dict[str, Any],
    data_root: str,
    adapter_name: str = "xrfv2",
    seed: int = 42,
    output_dir: str = "runs",
    profiles: tuple[str, ...] = ("earbuds_glasses", "glasses_only"),
    fp_hour_budget: float = 10.0,
    sample_seconds: float = 30.0,
    feature_set: str = "full",
) -> Path:
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    eval_cfg = config.get("eval", {})
    cal_split = str(eval_cfg.get("calibration_split", "val"))
    rep_split = str(eval_cfg.get("split", "test"))
    fs = 1.0 / float(eval_cfg.get("frame_time_s", 0.02))
    adapter = _adapter_from_name(
        adapter_name=adapter_name, data_root=data_root, seed=seed, config=config
    )
    positive_ids = _resolve_positive_ids(
        config=config, adapter_name=adapter_name, data_root=data_root
    )

    results: dict[str, Any] = {}
    coefs: dict[str, Any] = {}
    for profile in profiles:
        data = {
            s: _split_matrix(adapter, config, s, profile, positive_ids, fs, feature_set)
            for s in ("train", cal_split, rep_split)
        }
        x_tr, y_tr, _, names = data["train"]
        models = {
            "logreg": make_pipeline(
                StandardScaler(), LogisticRegression(max_iter=2000, random_state=seed)
            ),
            "gboost": HistGradientBoostingClassifier(
                max_iter=200, learning_rate=0.05, max_leaf_nodes=15, random_state=seed
            ),
        }
        prof: dict[str, Any] = {"num_features": len(names), "feature_names": names}
        for name, model in models.items():
            model.fit(x_tr, y_tr)
            out: dict[str, Any] = {}
            x_c, y_c, _, _ = data[cal_split]
            x_r, y_r, _, _ = data[rep_split]
            s_c = model.predict_proba(x_c)[:, 1]
            s_r = model.predict_proba(x_r)[:, 1]
            thr, met, cal_row = _choose_threshold(
                y_c, s_c, len(y_c) * sample_seconds / 3600.0, fp_hour_budget
            )
            out["threshold"] = thr
            out["budget_met_on_calibration"] = met
            out[cal_split] = {**cal_row, "auc": _auc(y_c, s_c)}
            out[rep_split] = {
                **_presence_metrics(y_r, s_r, thr, len(y_r) * sample_seconds / 3600.0),
                "auc": _auc(y_r, s_r),
            }
            prof[name] = out
        lr = models["logreg"][-1]
        coefs[profile] = sorted(
            zip(names, (float(c) for c in lr.coef_[0]), strict=True), key=lambda kv: -abs(kv[1])
        )
        # motion-std reference on the same samples
        _, y_c, m_c, _ = data[cal_split]
        _, y_r, m_r, _ = data[rep_split]
        thr, met, cal_row = _choose_threshold(
            y_c, m_c, len(y_c) * sample_seconds / 3600.0, fp_hour_budget
        )
        prof["motion_std"] = {
            "threshold": thr,
            "budget_met_on_calibration": met,
            cal_split: {**cal_row, "auc": _auc(y_c, m_c)},
            rep_split: {
                **_presence_metrics(y_r, m_r, thr, len(y_r) * sample_seconds / 3600.0),
                "auc": _auc(y_r, m_r),
            },
        }
        prof["num_samples"] = {s: int(len(data[s][1])) for s in data}
        results[profile] = prof

    run_dir = create_run_dir(
        base_dir=output_dir, config_dict=config, command_str="scripts/run_feature_models.py"
    )
    write_metrics(
        run_dir,
        {
            "task": "event_feature_models",
            "metric_mode": "sample_presence",
            "feature_set": feature_set,
            "fp_hour_budget": fp_hour_budget,
            "calibration_split": cal_split,
            "report_split": rep_split,
            "results": results,
        },
    )
    (run_dir / "logreg_coefficients.json").write_text(
        json.dumps(coefs, indent=2) + "\n", encoding="utf-8"
    )
    return run_dir


def run_feature_models_lopo(
    config: dict[str, Any],
    data_root: str,
    adapter_name: str = "xrfv2",
    seed: int = 42,
    output_dir: str = "runs",
    profiles: tuple[str, ...] = ("earbuds_glasses", "glasses_only"),
    fp_hour_budgets: tuple[float, ...] = (10.0, 7.0),
    sample_seconds: float = 30.0,
    feature_set: str = "compact",
) -> Path:
    """Choose thresholds with leave-one-participant-out on train + val.

    Why: a threshold chosen on only 3 val participants broke the FP/hour
    budget on the 3 test participants. Here every train and val participant
    is held out once. Each model is trained on the others and scores the
    held-out person. The threshold is chosen on these out-of-fold scores of
    13 people. The final model is trained on all 13 and test is read once.
    A stricter budget (default 7 per hour) is also reported as a safety margin.
    """
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    eval_cfg = config.get("eval", {})
    cal_split = str(eval_cfg.get("calibration_split", "val"))
    rep_split = str(eval_cfg.get("split", "test"))
    fs = 1.0 / float(eval_cfg.get("frame_time_s", 0.02))
    adapter = _adapter_from_name(
        adapter_name=adapter_name, data_root=data_root, seed=seed, config=config
    )
    participants = getattr(adapter, "sample_participant", None)
    if participants is None:
        raise ValueError("leave-one-participant-out needs data.participant_split")
    positive_ids = _resolve_positive_ids(
        config=config, adapter_name=adapter_name, data_root=data_root
    )

    def make(name: str) -> Any:
        if name == "logreg":
            return make_pipeline(
                StandardScaler(), LogisticRegression(max_iter=2000, random_state=seed)
            )
        return HistGradientBoostingClassifier(
            max_iter=200, learning_rate=0.05, max_leaf_nodes=15, random_state=seed
        )

    results: dict[str, Any] = {}
    for profile in profiles:
        dev_x, dev_y, dev_m, dev_g = [], [], [], []
        for split in ("train", cal_split):
            x, y, m, _ = _split_matrix(
                adapter, config, split, profile, positive_ids, fs, feature_set
            )
            dev_x.append(x)
            dev_y.append(y)
            dev_m.append(m)
            dev_g.extend(participants[int(i)] for i in adapter.split_ids(split))
        xd, yd, md = np.vstack(dev_x), np.concatenate(dev_y), np.concatenate(dev_m)
        gd = np.asarray(dev_g)
        xt, yt, mt, names = _split_matrix(
            adapter, config, rep_split, profile, positive_ids, fs, feature_set
        )
        hours_d = len(yd) * sample_seconds / 3600.0
        hours_t = len(yt) * sample_seconds / 3600.0
        prof: dict[str, Any] = {
            "num_features": len(names),
            "dev_participants": sorted(set(gd.tolist()), key=int),
            "num_samples": {"dev": int(len(yd)), rep_split: int(len(yt))},
        }

        scorers: dict[str, tuple[np.ndarray, np.ndarray]] = {"motion_std": (md, mt)}
        for name in ("logreg", "gboost"):
            oof = np.zeros(len(yd))
            for pid in np.unique(gd):
                held = gd == pid
                model = make(name).fit(xd[~held], yd[~held])
                oof[held] = model.predict_proba(xd[held])[:, 1]
            final = make(name).fit(xd, yd)
            scorers[name] = (oof, final.predict_proba(xt)[:, 1])

        for name, (s_dev, s_test) in scorers.items():
            out: dict[str, Any] = {"dev_oof_auc": _auc(yd, s_dev), "test_auc": _auc(yt, s_test)}
            for budget in fp_hour_budgets:
                thr, met, row = _choose_threshold(yd, s_dev, hours_d, budget)
                per_person = []
                for pid in np.unique(gd):
                    sel = gd == pid
                    pm = _presence_metrics(
                        yd[sel], s_dev[sel], thr, sel.sum() * sample_seconds / 3600.0
                    )
                    per_person.append(pm["fp_per_hour"])
                out[f"budget_{budget:g}"] = {
                    "threshold": thr,
                    "budget_met_on_dev": met,
                    "dev_oof": row,
                    "dev_fp_per_hour_by_person": {
                        "min": float(np.min(per_person)),
                        "median": float(np.median(per_person)),
                        "max": float(np.max(per_person)),
                    },
                    rep_split: _presence_metrics(yt, s_test, thr, hours_t),
                }
            prof[name] = out
        results[profile] = prof

    run_dir = create_run_dir(
        base_dir=output_dir,
        config_dict=config,
        command_str="scripts/run_feature_models.py --calibration lopo",
    )
    write_metrics(
        run_dir,
        {
            "task": "event_feature_models_lopo",
            "metric_mode": "sample_presence",
            "feature_set": feature_set,
            "fp_hour_budgets": list(fp_hour_budgets),
            "report_split": rep_split,
            "results": results,
        },
    )
    return run_dir


def evaluate_all_participants(
    config: dict[str, Any],
    data_root: str,
    adapter_name: str = "xrfv2",
    seed: int = 42,
    output_dir: str = "runs",
    profiles: tuple[str, ...] = ("earbuds_glasses", "glasses_only"),
    feature_sets: tuple[str, ...] = ("compact", "full"),
    fp_hour_budget_choose: float = 7.0,
    fp_hour_budget_target: float = 10.0,
    inner_folds: int = 5,
    sample_seconds: float = 30.0,
) -> Path:
    """Leave-one-participant-out over all 16 people (nested).

    For each person: the other 15 are the development set. The threshold is
    chosen on out-of-fold scores from a participant-grouped inner CV on those
    15 (budget `fp_hour_budget_choose`, a safety margin under the target).
    The final model is trained on the 15 and scores the held-out person once.
    No fixed test split is used, so no single group of people decides the
    result, and the 3-person test split that was read during development
    is not the only evidence.
    """
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    eval_cfg = config.get("eval", {})
    fs = 1.0 / float(eval_cfg.get("frame_time_s", 0.02))
    adapter = _adapter_from_name(
        adapter_name=adapter_name, data_root=data_root, seed=seed, config=config
    )
    participants = getattr(adapter, "sample_participant", None)
    if participants is None:
        raise ValueError("this evaluation needs data.participant_split")
    positive_ids = _resolve_positive_ids(
        config=config, adapter_name=adapter_name, data_root=data_root
    )

    def make(name: str) -> Any:
        if name == "logreg":
            return make_pipeline(
                StandardScaler(), LogisticRegression(max_iter=2000, random_state=seed)
            )
        return HistGradientBoostingClassifier(
            max_iter=200, learning_rate=0.05, max_leaf_nodes=15, random_state=seed
        )

    hours = lambda n: n * sample_seconds / 3600.0  # noqa: E731
    results: dict[str, Any] = {}
    for profile in profiles:
        for fset in feature_sets:
            xs, ys, ms, gs = [], [], [], []
            for split in adapter.available_splits:
                x, y, m, _ = _split_matrix(adapter, config, split, profile, positive_ids, fs, fset)
                xs.append(x)
                ys.append(y)
                ms.append(m)
                gs.extend(participants[int(i)] for i in adapter.split_ids(split))
            x_all, y_all, m_all = np.vstack(xs), np.concatenate(ys), np.concatenate(ms)
            g_all = np.asarray(gs)
            people = sorted(set(g_all.tolist()), key=int)

            for method in ("motion_std", "logreg", "gboost"):
                key = f"{profile}.{fset}.{method}"
                if method == "motion_std" and fset != feature_sets[0]:
                    continue
                if method == "motion_std":
                    key = f"{profile}.motion_std"
                scores = np.zeros(len(y_all))
                preds = np.zeros(len(y_all), dtype=bool)
                per_person: dict[str, Any] = {}
                for pid in people:
                    test = g_all == pid
                    dev = ~test
                    if method == "motion_std":
                        oof, s_test = m_all[dev], m_all[test]
                    else:
                        oof = np.zeros(int(dev.sum()))
                        xd, yd, gd = x_all[dev], y_all[dev], g_all[dev]
                        for tr, va in GroupKFold(n_splits=inner_folds).split(xd, yd, gd):
                            oof[va] = make(method).fit(xd[tr], yd[tr]).predict_proba(xd[va])[:, 1]
                        s_test = make(method).fit(xd, yd).predict_proba(x_all[test])[:, 1]
                    thr, _, _ = _choose_threshold(
                        y_all[dev], oof, hours(int(dev.sum())), fp_hour_budget_choose
                    )
                    scores[test] = s_test
                    preds[test] = s_test >= thr
                    pm = _presence_metrics(y_all[test], s_test, thr, hours(int(test.sum())))
                    per_person[pid] = {**pm, "threshold": thr}
                tp = int(np.sum(preds & (y_all == 1)))
                fp = int(np.sum(preds & (y_all == 0)))
                fn = int(np.sum(~preds & (y_all == 1)))
                prec = tp / (tp + fp) if tp + fp else 0.0
                rec = tp / (tp + fn) if tp + fn else 0.0
                f1s = np.array([v["f1"] for v in per_person.values()])
                fph = np.array([v["fp_per_hour"] for v in per_person.values()])
                results[key] = {
                    "pooled": {
                        "f1": 2 * prec * rec / (prec + rec) if prec + rec else 0.0,
                        "precision": prec,
                        "recall": rec,
                        "fp_per_hour": fp / hours(len(y_all)),
                    },
                    "per_person_f1": {"mean": float(f1s.mean()), "std": float(f1s.std())},
                    "per_person_fp_per_hour": {
                        "median": float(np.median(fph)),
                        "min": float(fph.min()),
                        "max": float(fph.max()),
                        "share_within_target": float(np.mean(fph <= fp_hour_budget_target)),
                    },
                    "per_person": per_person,
                }

    run_dir = create_run_dir(
        base_dir=output_dir,
        config_dict=config,
        command_str="scripts/evaluate_all_participants.py",
    )
    write_metrics(
        run_dir,
        {
            "task": "event_feature_models_lopo16",
            "metric_mode": "sample_presence",
            "fp_hour_budget_choose": fp_hour_budget_choose,
            "fp_hour_budget_target": fp_hour_budget_target,
            "inner_folds": inner_folds,
            "results": results,
        },
    )
    return run_dir


__all__ = ["evaluate_all_participants", "run_feature_models", "run_feature_models_lopo"]

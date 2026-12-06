"""Nested leave-one-competition-out training and calibration (preregistration §4.4).

For every outer fold (one held-out competition) and every model x feature set:

1. each of the 25 fixed configurations gets inner out-of-fold predictions on the training
   competitions (``GroupKFold(5)`` by competition);
2. the configuration with the lowest pooled inner Brier is selected;
3. the calibrators are fitted on that configuration's inner out-of-fold predictions;
4. it is refitted on all training competitions and predicts the held-out one.

The released model is the same procedure with every dev competition as training data (the
pseudo-fold ``"all"``). Nothing fitted ever sees the held-out competition, so LOCO scores
carry no tuning optimism. Work is parallel over (fold, configuration) pairs with
single-threaded, deterministic LightGBM fits, so reruns give identical bytes.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.model_selection import GroupKFold

from openxg import config
from openxg.calibration import METHODS, fit_all
from openxg.evaluation import brier, fold_labels, fold_order, modelled, single_team_mask
from openxg.features import FEATURE_SETS, MAIN_SETS
from openxg.models import N_CONFIGS, Schema, make_model, sample_configs, save_model

INNER_SPLITS = 5
RELEASE = "all"
PRED_DIR = config.PROCESSED / "predictions"
PRED_COLUMNS = ["shot_id", "match_id", "competition_id", "fold", "model", "feature_set", "calibration", "p", "is_goal"]
MAIN_KINDS = ("logreg", "lgbm")


@dataclass
class Study:
    """One (model kind, feature set) trained by nested LOCO on a set of shots."""

    kind: str
    feature_set: str              # label used in outputs, e.g. "T2" or "T3"
    columns: list[str]            # feature columns
    shots: pd.DataFrame           # modelled shots (non-penalty), aligned with ``frame``
    frame: pd.DataFrame           # feature frame aligned with ``shots``
    folds: np.ndarray             # outer fold label per shot
    penalties: pd.DataFrame       # penalty shots for the penalty rate (competition_id, is_goal)
    n_configs: int = N_CONFIGS
    inner_splits: int = INNER_SPLITS
    release: bool = True
    release_name: str | None = None
    fold_subset: list[str] | None = None
    configs: list[dict] = field(default_factory=list)

    def __post_init__(self):
        self.configs = sample_configs(self.kind, self.n_configs)


def _inner_oof(kind, schema, params, X, y, groups, train_idx, n_splits) -> np.ndarray:
    Xt, yt, gt = X[train_idx], y[train_idx], groups[train_idx]
    oof = np.empty(len(train_idx))
    for tr, va in GroupKFold(n_splits=n_splits).split(Xt, yt, gt):
        model = make_model(kind, schema, params).fit(Xt[tr], yt[tr])
        oof[va] = model.predict_proba(Xt[va])
    return oof


def _outer(kind, schema, params, X, y, train_idx, test_idx, oof):
    model = make_model(kind, schema, params).fit(X[train_idx], y[train_idx])
    cals = fit_all(oof, y[train_idx])
    raw = model.predict_proba(X[test_idx]) if len(test_idx) else np.empty(0)
    return model, cals, {m: cals[m].transform(raw) for m in METHODS}


def run_study(study: Study, n_jobs: int = -1, save_loco: bool = True, verbose: bool = True):
    """Returns (predictions DataFrame, tuning log DataFrame). Saves fold and release models."""
    t0 = time.perf_counter()
    schema = Schema.from_frame(study.frame, study.columns)
    X = schema.encode(study.frame)
    y = study.shots["is_goal"].to_numpy(bool)
    groups = study.shots["competition_id"].to_numpy()
    names = fold_order(study.folds)
    if study.fold_subset is not None:
        names = [n for n in names if n in study.fold_subset]
    outer = [(n, np.flatnonzero(study.folds != n), np.flatnonzero(study.folds == n)) for n in names]
    if study.release:
        outer.append((RELEASE, np.arange(len(y)), np.empty(0, dtype=int)))

    jobs = [(fi, ci) for fi in range(len(outer)) for ci in range(len(study.configs))]
    oofs = Parallel(n_jobs=n_jobs)(
        delayed(_inner_oof)(study.kind, schema, study.configs[ci], X, y, groups, outer[fi][1], study.inner_splits)
        for fi, ci in jobs
    )
    log_rows, chosen = [], {}
    for (fi, ci), oof in zip(jobs, oofs):
        name, train_idx, _ = outer[fi]
        score = brier(y[train_idx], oof)
        log_rows.append({"fold": name, "config": ci, "inner_brier": score,
                         "params": json.dumps(study.configs[ci], sort_keys=True)})
        if name not in chosen or score < chosen[name][1]:
            chosen[name] = (ci, score, oof)
    log = pd.DataFrame(log_rows)
    log["selected"] = [chosen[f][0] == c for f, c in zip(log["fold"], log["config"])]
    log.insert(0, "feature_set", study.feature_set)
    log.insert(0, "model", study.kind)

    fits = Parallel(n_jobs=n_jobs)(
        delayed(_outer)(study.kind, schema, study.configs[chosen[name][0]], X, y, tr, te, chosen[name][2])
        for name, tr, te in outer
    )

    pred_frames = []
    stem_name = f"{study.kind}_{study.feature_set}"
    pen = study.penalties
    for (name, tr, te), (model, cals, preds) in zip(outer, fits):
        train_comps = np.unique(groups[tr])
        pen_rate = float(pen.loc[pen["competition_id"].isin(train_comps), "is_goal"].mean()) if len(pen) else float("nan")
        extra = {"fold": name, "config": chosen[name][0], "inner_brier": chosen[name][1],
                 "penalty_rate": pen_rate, "n_train": int(len(tr)), "feature_set": study.feature_set,
                 "data_version": config.data_version()}
        if name == RELEASE:
            save_model(model, cals, config.WEIGHTS / (study.release_name or stem_name), extra)
            continue
        if save_loco:
            save_model(model, cals, config.LOCO_MODELS / stem_name / name, extra)
        sub = study.shots.iloc[te]
        for method in METHODS:
            pred_frames.append(pd.DataFrame({
                "shot_id": sub["shot_id"].to_numpy(), "match_id": sub["match_id"].to_numpy(),
                "competition_id": sub["competition_id"].to_numpy(), "fold": name, "model": study.kind,
                "feature_set": study.feature_set, "calibration": method, "p": preds[method],
                "is_goal": sub["is_goal"].to_numpy(bool),
            }))
    preds = pd.concat(pred_frames, ignore_index=True) if pred_frames else pd.DataFrame(columns=PRED_COLUMNS)
    if verbose:
        print(f"  {stem_name}: {len(outer)} outer folds x {len(study.configs)} configs "
              f"in {time.perf_counter() - t0:.0f}s")
    return preds, log


def load_dev() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """(non-penalty shots, their features, penalty shots, matches), all dev, aligned."""
    shots = pd.read_parquet(config.SHOTS_DEV)
    feats = pd.read_parquet(config.FEATURES_DEV)
    if not feats["shot_id"].equals(shots["shot_id"]):
        raise RuntimeError("features_dev is out of date with shots_dev; run `python -m openxg features`")
    keep = modelled(shots).to_numpy()
    matches = pd.read_parquet(config.MATCHES)
    return (shots[keep].reset_index(drop=True), feats[keep].reset_index(drop=True),
            shots[~keep].reset_index(drop=True), matches)


def _write_combined() -> None:
    """Concatenate the per-study prediction files into the contract files (§6.3)."""
    order = [(k, s) for k in ("logreg", "lgbm") for s in MAIN_SETS]
    main = [PRED_DIR / f"{k}_{s}.parquet" for k, s in order]
    main = [p for p in main if p.exists()]
    if main:
        pd.concat([pd.read_parquet(p) for p in main], ignore_index=True).to_parquet(config.PREDICTIONS_DEV, index=False)
    abl = [PRED_DIR / f"lgbm_free_{s}.parquet" for s in MAIN_SETS]
    abl = [p for p in abl if p.exists()]
    if abl:
        pd.concat([pd.read_parquet(p) for p in abl], ignore_index=True).to_parquet(config.PREDICTIONS_ABLATION_DEV, index=False)


def run(kinds=None, sets=None, n_jobs: int = -1, no_single_team: bool = True) -> None:
    kinds = list(kinds or ("logreg", "lgbm", "lgbm_free"))
    sets = list(sets or MAIN_SETS)
    shots, feats, pens, matches = load_dev()
    folds = fold_labels(shots)
    PRED_DIR.mkdir(parents=True, exist_ok=True)
    config.TUNING.mkdir(parents=True, exist_ok=True)
    print(f"nested LOCO on {len(shots)} non-penalty dev shots, {len(set(folds))} folds")
    for kind in kinds:
        for fs in sets:
            study = Study(kind, fs, FEATURE_SETS[fs], shots, feats, folds, pens,
                          release=kind in MAIN_KINDS)
            preds, log = run_study(study, n_jobs=n_jobs)
            preds.to_parquet(PRED_DIR / f"{kind}_{fs}.parquet", index=False)
            log.to_csv(config.TUNING / f"{kind}_{fs}.csv", index=False, lineterminator="\n")
    _write_combined()

    # Preregistration §5.5: LightGBM-T2 retrained without single-team seasons.
    if no_single_team and "lgbm" in kinds and "T2" in sets:
        keep = ~single_team_mask(shots, matches)
        s2, f2 = shots[keep].reset_index(drop=True), feats[keep].reset_index(drop=True)
        study = Study("lgbm", "T2", FEATURE_SETS["T2"], s2, f2, folds[keep], pens, release=False)
        preds, log = run_study(study, n_jobs=n_jobs, save_loco=False)
        preds.to_parquet(config.PREDICTIONS_NO_SINGLE_DEV, index=False)
        log.to_csv(config.TUNING / "lgbm_T2_no_single_team.csv", index=False, lineterminator="\n")


def penalty_rate_all_dev() -> float:
    shots = pd.read_parquet(config.SHOTS_DEV, columns=["is_penalty", "is_goal"])
    return float(shots.loc[shots["is_penalty"], "is_goal"].mean())


def weights_path(kind: str, feature_set: str) -> Path:
    return config.WEIGHTS / f"{kind}_{feature_set}"

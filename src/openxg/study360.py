"""The 360 stretch study, EC3 (preregistration §6).

T2 and T3 are trained by the same nested LOCO procedure on the **same** shots, the dev shots
with a 360 shot frame, and scored on the same held-out shots. So the only difference
between them is the 360 features. LightGBM-T2 trained on all dev data is added as a
context row. Results are reported whatever they show.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from openxg import config, evaluate, evaluation as ev
from openxg.calibration import METHODS
from openxg.features import FEATURE_SETS, T3_EXTRA
from openxg.train import Study, load_dev, run_study

KINDS = ("logreg", "lgbm")
LABEL_T2 = "T2_360"  # T2 trained on the 360 subset only


def load_360() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """(shots, features incl. T3, penalties, matches) for dev non-penalty shots with a 360 shot frame."""
    shots, feats, pens, matches = load_dev()
    t3 = pd.read_parquet(config.FEATURES360_DEV)
    keep = shots["shot_id"].isin(set(t3["shot_id"])).to_numpy()
    shots, feats = shots[keep].reset_index(drop=True), feats[keep].reset_index(drop=True)
    feats = feats.merge(t3, on="shot_id", how="left", validate="one_to_one")
    assert feats["shot_id"].equals(shots["shot_id"])
    pens = pens[pens["match_id"].isin(set(shots["match_id"]))]
    return shots, feats, pens, matches


def run(n_jobs: int = -1) -> None:
    shots, feats, pens, matches = load_360()
    folds = ev.fold_labels(shots)
    print(f"360 study: {len(shots)} non-penalty shots, folds {ev.fold_order(folds)}")
    preds, logs = [], []
    for kind in KINDS:
        for label, cols, release_name in ((LABEL_T2, FEATURE_SETS["T2"], f"{kind}_T2on360"),
                                          ("T3", FEATURE_SETS["T3"], f"{kind}_T3")):
            study = Study(kind, label, cols, shots, feats, folds, pens, release=True, release_name=release_name)
            p, log = run_study(study, n_jobs=n_jobs, save_loco=False)
            preds.append(p)
            logs.append(log)
    preds = pd.concat(preds, ignore_index=True)
    preds.to_parquet(config.PREDICTIONS_360_DEV, index=False)
    config.STUDY360.mkdir(parents=True, exist_ok=True)
    pd.concat(logs).to_csv(config.STUDY360 / "tuning.csv", index=False, lineterminator="\n")
    score_360(preds, shots, feats, matches)


def score_360(preds: pd.DataFrame, shots: pd.DataFrame, feats: pd.DataFrame, matches: pd.DataFrame,
              out=None, context: bool = True) -> None:
    out = out or config.STUDY360
    attrs = evaluate.attributes(shots, feats, matches)
    if context and config.PREDICTIONS_DEV.exists():
        main = pd.read_parquet(config.PREDICTIONS_DEV)
        main = main[(main["model"] == "lgbm") & (main["feature_set"] == "T2") & main["shot_id"].isin(set(shots["shot_id"]))]
        # Still out of competition (each came from a model that never saw its competition);
        # relabelled so the folds group shots exactly as the 360 study does.
        fold_360 = dict(zip(shots["shot_id"], ev.fold_labels(shots)))
        main = main.assign(feature_set="T2_all_dev", fold=main["shot_id"].map(fold_360))
        preds = pd.concat([preds, main], ignore_index=True)
    res = evaluate.score(preds, attrs)
    evaluate.write_tables(res, out, attrs, matches, figures=True,
                          forest_keys=[(k, s, "platt") for k in KINDS for s in (LABEL_T2, "T3")])

    pairs = [((k, "T3", c), (k, LABEL_T2, c)) for k in KINDS for c in METHODS]
    pairs += [((k, "T3", c), ("lgbm", "T2_all_dev", c)) for k in KINDS for c in METHODS]
    evaluate.paired_table(res, attrs, pairs).round(6).to_csv(out / "paired_T3_minus_T2.csv", index=False,
                                                             lineterminator="\n")
    # Same comparison on the international tournaments only (no single-team seasons).
    intl = ~attrs["single_team"].to_numpy()
    d = evaluate.paired_table(res, attrs, pairs, mask=intl)
    d.round(6).to_csv(out / "paired_T3_minus_T2_no_single_team.csv", index=False, lineterminator="\n")
    sub_attrs = attrs[intl].reset_index(drop=True)
    sres = evaluate.score(preds[preds["shot_id"].isin(set(sub_attrs["shot_id"]))], sub_attrs, groups_on=False)
    evaluate.write_tables(sres, out / "no_single_team", sub_attrs, matches, figures=False)

    # Data coverage, for the write-up (feedback F1).
    cov = (attrs.assign(fold=res["folds"]).groupby("fold")
           .agg(shots=("shot_id", "size"), goals=("is_goal", "sum"), matches=("match_id", "nunique"),
                single_team=("single_team", "mean")).reset_index())
    cov.insert(1, "competition", cov["fold"].map(evaluate.fold_names(matches, res["folds"])))
    cov.to_csv(out / "coverage.csv", index=False, lineterminator="\n")
    t3_summary = feats[T3_EXTRA].astype(float).describe().T.round(4)
    t3_summary.to_csv(out / "t3_feature_summary.csv", lineterminator="\n")
    print(f"wrote {out}")

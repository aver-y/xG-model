"""Evaluation tables and figures (preregistration §5). Dev data only.

``score`` turns a long predictions table (contract §6.3) into every table the
preregistration promises: pooled metrics, per-competition calibration intercept and slope
with a random-effects summary and prediction interval (the headline), subgroups, paired
comparisons and reliability diagrams. ``run`` applies it to the main study, the
monotonicity ablation and the no-single-team analyses, adds the constant and StatsBomb
baselines, and picks the released calibration per model by the preregistered rule.
"""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402

from openxg import config, evaluation as ev  # noqa: E402
from openxg.calibration import METHODS, Calibrator  # noqa: E402
from openxg.features import MAIN_SETS  # noqa: E402

ALPHA_TARGET = (-0.1, 0.1)
BETA_TARGET = (0.9, 1.1)
KEY = ["model", "feature_set", "calibration"]
PRIMARY = [("lgbm", "T2"), ("lgbm", "TR"), ("logreg", "T0")]

POSITION_GROUP = {
    "Goalkeeper": "GK",
    **{p: "DF" for p in ["Right Back", "Left Back", "Right Center Back", "Left Center Back", "Center Back",
                         "Right Wing Back", "Left Wing Back"]},
    **{p: "MF" for p in ["Right Defensive Midfield", "Left Defensive Midfield", "Center Defensive Midfield",
                         "Right Midfield", "Left Midfield", "Right Center Midfield", "Left Center Midfield",
                         "Center Midfield", "Right Attacking Midfield", "Left Attacking Midfield",
                         "Center Attacking Midfield"]},
    **{p: "FW" for p in ["Right Wing", "Left Wing", "Right Center Forward", "Left Center Forward",
                         "Center Forward", "Secondary Striker"]},
}

SUBGROUPS = {
    "header": lambda a: a["body_part"] == "Head",
    "female": lambda a: a["gender"] == "female",
    "male": lambda a: a["gender"] == "male",
    "position_FW": lambda a: a["position_group"] == "FW",
    "position_MF": lambda a: a["position_group"] == "MF",
    "position_DF": lambda a: a["position_group"] == "DF",
    "direct_free_kick": lambda a: a["shot_type"] == "Free Kick",
    "from_corner": lambda a: a["play_pattern"] == "From Corner",
    "from_free_kick": lambda a: a["play_pattern"] == "From Free Kick",
    "rebound": lambda a: a["is_rebound"],
    "single_team_season": lambda a: a["single_team"],
    "other_seasons": lambda a: ~a["single_team"],
    "long_range_gt25": lambda a: a["distance"] > 25,
    "tight_angle_lt0.2": lambda a: a["angle"] < 0.2,
}


# ---------------------------------------------------------------- inputs

def attributes(shots: pd.DataFrame, feats: pd.DataFrame, matches: pd.DataFrame) -> pd.DataFrame:
    """Per-shot attributes for grouping (never model inputs)."""
    return pd.DataFrame({
        "shot_id": shots["shot_id"].to_numpy(),
        "match_id": shots["match_id"].to_numpy(),
        "competition_id": shots["competition_id"].to_numpy(),
        "is_goal": shots["is_goal"].to_numpy(bool),
        "body_part": shots["body_part"].to_numpy(),
        "gender": shots["gender"].to_numpy(),
        "position_group": shots["position"].map(POSITION_GROUP).fillna("other").to_numpy(),
        "shot_type": shots["shot_type"].to_numpy(),
        "play_pattern": shots["play_pattern"].to_numpy(),
        "is_rebound": shots["prev_shot_same_possession"].to_numpy(bool),
        "single_team": ev.single_team_mask(shots, matches),
        "distance": feats["distance"].to_numpy(float),
        "angle": feats["angle"].to_numpy(float),
    })


def baselines(attrs: pd.DataFrame, folds: np.ndarray, sbxg: np.ndarray) -> pd.DataFrame:
    """Constant (training-fold rate) and StatsBomb rows (as shipped, Platt per fold)."""
    y = attrs["is_goal"].to_numpy(bool)
    rows = []
    for name in ev.fold_order(folds):
        te, tr = folds == name, folds != name
        rate = y[tr].mean()
        platt = Calibrator("platt").fit(sbxg[tr], y[tr])
        for model, cal, p in (("constant", "none", np.full(te.sum(), rate)),
                              ("statsbomb", "none", ev.clip(sbxg[te])),
                              ("statsbomb", "platt", platt.transform(sbxg[te]))):
            rows.append(pd.DataFrame({
                "shot_id": attrs["shot_id"].to_numpy()[te], "match_id": attrs["match_id"].to_numpy()[te],
                "competition_id": attrs["competition_id"].to_numpy()[te], "fold": name, "model": model,
                "feature_set": "-", "calibration": cal, "p": p, "is_goal": y[te],
            }))
    return pd.concat(rows, ignore_index=True)


def wide(preds: pd.DataFrame, shot_ids: np.ndarray) -> tuple[list[tuple], np.ndarray, np.ndarray]:
    """(config keys, P matrix [shots x configs] in ``shot_ids`` order, fold per shot)."""
    keys, cols, fold = [], [], None
    pos = pd.Series(np.arange(len(shot_ids)), index=shot_ids)
    for key, g in preds.groupby(KEY, sort=False):
        if len(g) != len(shot_ids) or not g["shot_id"].is_unique or not g["shot_id"].isin(pos.index).all():
            raise ValueError(f"{key}: needs exactly one prediction per evaluated shot")
        p = np.empty(len(shot_ids))
        idx = pos.loc[g["shot_id"].to_numpy()].to_numpy()
        p[idx] = g["p"].to_numpy(float)
        if not ((p > 0) & (p < 1)).all():
            raise ValueError(f"{key}: predictions must be strictly inside (0, 1)")
        f = np.empty(len(shot_ids), dtype=object)
        f[idx] = g["fold"].to_numpy()
        if fold is None:
            fold = f
        elif not np.array_equal(fold, f):
            raise ValueError(f"{key}: fold assignment differs between configs")
        keys.append(tuple(key))
        cols.append(p)
    return keys, np.column_stack(cols), fold


# ---------------------------------------------------------------- scoring

def _score_config(key, p, attrs, folds, fold_names, seed, groups_on: bool):
    y = attrs["is_goal"].to_numpy(float)
    boot = ev.MatchBootstrap(attrs["match_id"].to_numpy(), attrs["competition_id"].to_numpy(), seed=seed)
    base = dict(zip(KEY, key))
    pooled = {**base, **ev.summarise(boot, y, p, auc_ci=True)}
    comps = []
    for name in fold_names:
        m = folds == name
        comps.append({**base, "fold": name, **ev.summarise(boot, y, p, m)})
    comp_df = pd.DataFrame(comps)
    if key[0] == "constant":
        # A constant has no spread, so a calibration slope means nothing (only its tiny
        # between-fold variation would be fitted). Report it as undefined.
        beta_cols = ["beta", "beta_lo", "beta_hi", "beta_se"]
        pooled.update({c: np.nan for c in beta_cols})
        comp_df[beta_cols] = np.nan
    for par in ("alpha", "beta"):
        re = ev.random_effects(comp_df[par], comp_df[f"{par}_se"])
        for k in ("mean", "ci_lo", "ci_hi", "pi_lo", "pi_hi", "tau2", "I2", "k"):
            pooled[f"re_{par}_{k}"] = re[k]
    pooled["n_comp_alpha_ci_excludes_0"] = int(((comp_df["alpha_lo"] > 0) | (comp_df["alpha_hi"] < 0)).sum())
    pooled["n_comp_beta_ci_excludes_1"] = int(((comp_df["beta_lo"] > 1) | (comp_df["beta_hi"] < 1)).sum())
    pooled["meets_alpha_target"] = bool(ALPHA_TARGET[0] <= pooled["re_alpha_mean"] <= ALPHA_TARGET[1])
    pooled["meets_beta_target"] = bool(BETA_TARGET[0] <= pooled["re_beta_mean"] <= BETA_TARGET[1])
    subs = []
    if groups_on:
        for name, fn in SUBGROUPS.items():
            m = np.asarray(fn(attrs), dtype=bool)
            if m.sum() >= 30:
                subs.append({**base, "subgroup": name, **ev.summarise(boot, y, p, m)})
    subs = pd.DataFrame(subs)
    if key[0] == "constant" and len(subs):
        subs[["beta", "beta_lo", "beta_hi", "beta_se"]] = np.nan
    rel = ev.reliability_table(y, p)
    rel_q = ev.reliability_table(y, p, quantile=True)
    return pooled, comp_df, subs, rel, rel_q


def score(preds: pd.DataFrame, attrs: pd.DataFrame, n_jobs: int = -1, groups_on: bool = True,
          seed: int = config.SEED) -> dict:
    """Every evaluation table for the configs in ``preds`` on the shots in ``attrs``."""
    keys, P, folds = wide(preds, attrs["shot_id"].to_numpy())
    names = ev.fold_order(folds)
    results = Parallel(n_jobs=n_jobs)(
        delayed(_score_config)(k, P[:, i], attrs, folds, names, seed, groups_on) for i, k in enumerate(keys))
    pooled = pd.DataFrame([r[0] for r in results])
    comp = pd.concat([r[1] for r in results], ignore_index=True)
    subs = pd.concat([r[2] for r in results], ignore_index=True) if groups_on else pd.DataFrame()
    rel = {k: (r[3], r[4]) for k, r in zip(keys, results)}
    return {"keys": keys, "P": P, "folds": folds, "pooled": pooled, "by_competition": comp,
            "subgroups": subs, "reliability": rel}


def paired_table(res: dict, attrs: pd.DataFrame, pairs: list[tuple[tuple, tuple]], seed: int = config.SEED,
                 mask: np.ndarray | None = None) -> pd.DataFrame:
    y = attrs["is_goal"].to_numpy(float)
    boot = ev.MatchBootstrap(attrs["match_id"].to_numpy(), attrs["competition_id"].to_numpy(), seed=seed)
    idx = {k: i for i, k in enumerate(res["keys"])}
    rows = []
    for a, b in pairs:
        if a not in idx or b not in idx or a == b:
            continue
        d = ev.paired_difference(boot, y, res["P"][:, idx[a]], res["P"][:, idx[b]], mask=mask)
        rows.append({"a": "/".join(a), "b": "/".join(b), **d})
    return pd.DataFrame(rows)


def release_calibrations(res: dict, attrs: pd.DataFrame, models: list[tuple[str, str]]) -> pd.DataFrame:
    """Preregistration §4.4: the simplest method whose Brier is not significantly worse than the best."""
    pooled = res["pooled"].set_index(KEY)
    rows = []
    for model, fs in models:
        sub = pooled.loc[[(model, fs, c) for c in METHODS if (model, fs, c) in pooled.index]]
        if sub.empty:
            continue
        best = sub["brier"].idxmin()[2]
        chosen = None
        for c in METHODS:
            if c == best:
                chosen = c
                break
            d = paired_table(res, attrs, [((model, fs, c), (model, fs, best))]).iloc[0]
            if d["d_brier_lo"] <= 0 <= d["d_brier_hi"]:
                chosen = c
                break
        rows.append({"model": model, "feature_set": fs, "lowest_brier": best, "released": chosen})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- figures

def reliability_figure(rel: pd.DataFrame, title: str, path) -> None:
    fig, (ax, axh) = plt.subplots(2, 1, figsize=(4.6, 5.2), height_ratios=[3, 1], sharex=True)
    lim = max(0.05, float(min(1.0, max(rel["bin_hi"].max(), rel["observed"].max()) * 1.05)))
    ax.plot([0, lim], [0, lim], color="#9a9a9a", lw=1, ls="--", label="perfect calibration")
    # Clip at 0: in a bin with no goals (or only goals) the Wilson bound lands a rounding error
    # past the observed rate.
    mean_p, obs = rel["mean_p"].to_numpy(float), rel["observed"].to_numpy(float)
    lo, hi = rel["lo"].to_numpy(float), rel["hi"].to_numpy(float)
    ax.errorbar(mean_p, obs, yerr=[np.maximum(0, obs - lo), np.maximum(0, hi - obs)],
                fmt="o", color="#2a6fb0", ms=4, capsize=2, lw=1, label="observed (Wilson 95%)")
    ax.set_xlim(0, lim)
    ax.set_ylim(0, lim)
    ax.set_ylabel("observed goal rate")
    ax.set_title(title, fontsize=9)
    ax.legend(fontsize=7, loc="upper left", frameon=False)
    axh.bar(mean_p, rel["n"].to_numpy(float), width=lim / 30, color="#2a6fb0")
    axh.set_yscale("log")
    axh.set_ylabel("shots")
    axh.set_xlabel("mean predicted xG in bin")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def forest_figure(comp: pd.DataFrame, pooled_row: pd.Series, names: dict, title: str, path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(8.5, 0.32 * len(comp) + 1.8), sharey=True)
    ylab = [names.get(f, f) for f in comp["fold"]]
    ys = np.arange(len(comp))[::-1]
    for ax, par, ref, target in ((axes[0], "alpha", 0.0, ALPHA_TARGET), (axes[1], "beta", 1.0, BETA_TARGET)):
        ax.axvspan(*target, color="#e8f0e3", zorder=0)
        ax.axvline(ref, color="#9a9a9a", lw=1, ls="--")
        # Intervals are drawn from their bounds: a percentile bootstrap CI for a small
        # competition can exclude its own point estimate.
        ax.hlines(ys, comp[f"{par}_lo"], comp[f"{par}_hi"], color="#2a6fb0", lw=1)
        ax.plot(comp[par], ys, "s", color="#2a6fb0", ms=3.5)
        m, lo, hi = pooled_row[f"re_{par}_mean"], pooled_row[f"re_{par}_pi_lo"], pooled_row[f"re_{par}_pi_hi"]
        ax.hlines([-1.3], [pooled_row[f"re_{par}_ci_lo"]], [pooled_row[f"re_{par}_ci_hi"]], color="#b03a2a", lw=2.5)
        ax.plot([m], [-1.3], "D", color="#b03a2a", ms=5)
        ax.plot([lo, hi], [-1.9, -1.9], color="#b03a2a", lw=1)
        ax.set_xlabel({"alpha": "calibration intercept α (slope fixed at 1)", "beta": "calibration slope β"}[par],
                      fontsize=8)
    axes[0].set_yticks(list(ys) + [-1.3, -1.9])
    axes[0].set_yticklabels(ylab + ["pooled (random effects)", "95% prediction interval"], fontsize=7)
    fig.suptitle(title, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def fold_names(matches: pd.DataFrame, folds) -> dict:
    names = matches.groupby("competition_id")["competition_name"].first()
    return {f: ("small competitions" if f == "small" else str(names.get(int(f), f))) for f in set(folds)}


def write_tables(res: dict, out, attrs: pd.DataFrame, matches: pd.DataFrame, figures: bool = True,
                 forest_keys=None) -> None:
    out.mkdir(parents=True, exist_ok=True)
    names = fold_names(matches, res["folds"])
    pooled = res["pooled"].round(5)
    pooled.to_csv(out / "metrics_pooled.csv", index=False, lineterminator="\n")
    comp = res["by_competition"].copy()
    comp.insert(4, "competition", comp["fold"].map(names))
    comp.round(5).to_csv(out / "metrics_by_competition.csv", index=False, lineterminator="\n")
    if len(res["subgroups"]):
        res["subgroups"].round(5).to_csv(out / "subgroups.csv", index=False, lineterminator="\n")
    rel_rows = []
    for k, (r, rq) in res["reliability"].items():
        for kind, t in (("equal_width", r), ("quantile", rq)):
            rel_rows.append(t.assign(model=k[0], feature_set=k[1], calibration=k[2], binning=kind))
    pd.concat(rel_rows).round(5).to_csv(out / "reliability.csv", index=False, lineterminator="\n")
    if not figures:
        return
    fig_dir = out / "figures"
    fig_dir.mkdir(exist_ok=True)
    pidx = res["pooled"].set_index(KEY)
    for k, (r, _) in res["reliability"].items():
        row = pidx.loc[k]
        reliability_figure(r, f"{'/'.join(k)}  Brier {row['brier']:.4f}  α {row['re_alpha_mean']:+.3f}  "
                              f"β {row['re_beta_mean']:.3f}", fig_dir / f"reliability_{'_'.join(k)}.png")
    for k in forest_keys or []:
        if k in pidx.index:
            c = res["by_competition"]
            c = c[(c["model"] == k[0]) & (c["feature_set"] == k[1]) & (c["calibration"] == k[2])]
            forest_figure(c, pidx.loc[k], names, f"Per-competition calibration, out of competition: {'/'.join(k)}",
                          fig_dir / f"forest_{'_'.join(k)}.png")


# ---------------------------------------------------------------- main

def load_inputs():
    from openxg.train import load_dev

    shots, feats, _, matches = load_dev()
    attrs = attributes(shots, feats, matches)
    sb = pd.read_parquet(config.SBXG_DEV).set_index("shot_id").loc[attrs["shot_id"], "statsbomb_xg"].to_numpy(float)
    if np.isnan(sb).any():
        raise RuntimeError(f"{np.isnan(sb).sum()} non-penalty dev shots have no statsbomb_xg")
    return shots, feats, matches, attrs, sb


def run(n_jobs: int = -1) -> None:
    shots, feats, matches, attrs, sb = load_inputs()
    folds = ev.fold_labels(shots)
    preds = pd.read_parquet(config.PREDICTIONS_DEV)
    preds = pd.concat([preds, baselines(attrs, folds, sb)], ignore_index=True)
    print(f"evaluating {preds.groupby(KEY).ngroups} configs on {len(attrs)} held-out shots")
    res = score(preds, attrs, n_jobs=n_jobs)

    released = release_calibrations(res, attrs, [(m, s) for m in ("logreg", "lgbm") for s in MAIN_SETS])
    rel_keys = [(r.model, r.feature_set, r.released) for r in released.itertuples()]
    forest = rel_keys + [("statsbomb", "-", "none"), ("statsbomb", "-", "platt")]
    write_tables(res, config.EVAL, attrs, matches, forest_keys=forest)
    released.to_csv(config.EVAL / "release_calibration.csv", index=False, lineterminator="\n")
    _write_defaults({f"{r.model}_{r.feature_set}": r.released for r in released.itertuples()})

    ref, sbk = ("logreg", "T0", "none"), ("statsbomb", "-", "none")
    pairs = [(k, ref) for k in res["keys"]] + [(k, sbk) for k in res["keys"]]
    pairs += [((m, s, c), (m, s, "none")) for m, s, c in res["keys"] if c != "none" and m in ("logreg", "lgbm")]
    paired_table(res, attrs, pairs).round(6).to_csv(config.EVAL / "paired.csv", index=False, lineterminator="\n")

    # Monotonicity ablation (preregistration §4.3): same shots, constrained vs free.
    if config.PREDICTIONS_ABLATION_DEV.exists():
        abl = pd.concat([pd.read_parquet(config.PREDICTIONS_ABLATION_DEV),
                         preds[preds["model"] == "lgbm"]], ignore_index=True)
        ares = score(abl, attrs, n_jobs=n_jobs)
        pairs = [(("lgbm_free", s, c), ("lgbm", s, c)) for s in MAIN_SETS for c in METHODS]
        d = paired_table(ares, attrs, pairs)
        p = ares["pooled"].set_index(KEY)
        bind = ares["subgroups"]
        bind = bind[bind["subgroup"].isin(["long_range_gt25", "tight_angle_lt0.2"])]
        out = config.EVAL / "monotonicity"
        out.mkdir(parents=True, exist_ok=True)
        d.round(6).to_csv(out / "paired_free_minus_constrained.csv", index=False, lineterminator="\n")
        p.reset_index().round(5).to_csv(out / "metrics_pooled.csv", index=False, lineterminator="\n")
        bind.round(5).to_csv(out / "binding_regions.csv", index=False, lineterminator="\n")

    # Without single-team seasons (preregistration §5.5): same predictions on the other shots,
    # plus LightGBM-T2 retrained without them.
    keep = ~attrs["single_team"].to_numpy()
    sub_attrs = attrs[keep].reset_index(drop=True)
    sub_preds = preds[preds["shot_id"].isin(set(sub_attrs["shot_id"]))]
    if config.PREDICTIONS_NO_SINGLE_DEV.exists():
        retr = pd.read_parquet(config.PREDICTIONS_NO_SINGLE_DEV).assign(model="lgbm_retrained_no_single_team")
        sub_preds = pd.concat([sub_preds, retr], ignore_index=True)
    sres = score(sub_preds, sub_attrs, n_jobs=n_jobs, groups_on=False)
    out = config.EVAL / "no_single_team"
    write_tables(sres, out, sub_attrs, matches, figures=False)
    pairs = [(("lgbm_retrained_no_single_team", "T2", c), ("lgbm", "T2", c)) for c in METHODS]
    pairs += [(k, ref) for k in sres["keys"]] + [(k, sbk) for k in sres["keys"]]
    paired_table(sres, sub_attrs, pairs).round(6).to_csv(out / "paired.csv", index=False, lineterminator="\n")
    print(f"wrote {config.EVAL}")


def _write_defaults(new: dict) -> None:
    path = config.WEIGHTS / "defaults.json"
    cur = json.loads(path.read_text()) if path.exists() else {}
    cur.update(new)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(dict(sorted(cur.items())), indent=1) + "\n", encoding="utf-8", newline="\n")

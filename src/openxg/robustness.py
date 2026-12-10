"""TR under tracking noise, occlusion and detection error (preregistration §7).

Each held-out competition is predicted by the model and calibrator of its own LOCO fold,
using that model's released calibration, after the test inputs are perturbed. Training data
stays clean, except in the noise-trained variant. T0 needs only the shot location, so it is
the reference line: it gets the same shot-location noise and is unaffected by dropped
players.

Detection error (§7.3) works on the clean predictions: missed and spurious shots change the
team-match totals that later projects sum, not any single xG value.
"""

from __future__ import annotations

import json
import zlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402

from openxg import config, evaluation as ev, threesixty  # noqa: E402
from openxg.calibration import fit_all  # noqa: E402
from openxg.features import FEATURE_SETS, build_features  # noqa: E402
from openxg.models import load_model, make_model  # noqa: E402
from openxg.train import INNER_SPLITS, _inner_oof, load_dev  # noqa: E402

MODELS = [("lgbm", "TR"), ("logreg", "TR"), ("lgbm", "T0"), ("logreg", "T0")]
NOISE = (0.5, 1.0, 2.0, 3.0)
DROP = (0.1, 0.25, 0.5)
SEEDS = 5
NOISE_TRAINED = (1.0, 2.0)
RECALL = (1.0, 0.95, 0.9, 0.8)
PRECISION = (1.0, 0.95, 0.9)
DETECTION_REPS = 200


# ---------------------------------------------------------------- perturbations

def add_noise(shots: pd.DataFrame, ff: pd.DataFrame, sigma: float, rng) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Independent Gaussian noise (sd ``sigma`` yd per axis) on the shot and every player."""
    s, f = shots.copy(), ff.copy()
    s["x"] = s["x"] + rng.normal(0, sigma, len(s))
    s["y"] = np.clip(s["y"] + rng.normal(0, sigma, len(s)), 0, 80)
    f["x"] = f["x"] + rng.normal(0, sigma, len(f))
    f["y"] = f["y"] + rng.normal(0, sigma, len(f))
    s["x"] = np.minimum(s["x"], 119.95)
    return s, f


def drop_players(ff: pd.DataFrame, q: float, rng) -> pd.DataFrame:
    """Each player except the opposing keeper disappears with probability ``q``."""
    keeper = ff["is_keeper"].to_numpy(bool) & ~ff["teammate"].to_numpy(bool)
    keep = keeper | (rng.random(len(ff)) >= q)
    return ff[keep]


def drop_keeper(ff: pd.DataFrame, shot_ids: np.ndarray, q: float, rng) -> pd.DataFrame:
    """The opposing keeper of each shot disappears with probability ``q``."""
    gone = set(shot_ids[rng.random(len(shot_ids)) < q])
    keeper = ff["is_keeper"].to_numpy(bool) & ~ff["teammate"].to_numpy(bool)
    return ff[~(keeper & ff["shot_id"].isin(gone).to_numpy())]


# ---------------------------------------------------------------- prediction with fold models

class FoldModels:
    """The LOCO fold models of one (kind, set) with a fixed calibration."""

    def __init__(self, kind: str, fs: str, calibration: str, folds: np.ndarray):
        self.kind, self.fs, self.cal = kind, fs, calibration
        self.models = {f: load_model(config.LOCO_MODELS / f"{kind}_{fs}" / f) for f in ev.fold_order(folds)}

    def predict(self, feats: pd.DataFrame, folds: np.ndarray) -> np.ndarray:
        p = np.empty(len(feats))
        for f, (m, cals, _) in self.models.items():
            idx = folds == f
            if idx.any():
                p[idx] = cals[self.cal].transform(m.predict_proba(m.schema.encode(feats[idx])))
        return p


def metrics(y, p, folds) -> dict:
    return {"brier": ev.brier(y, p), "log_loss": ev.log_loss(y, p), "auc": ev.auc(y, p),
            **ev.per_competition_re(y, p, folds)}


def _condition(name, level, seed, shots, ff, fold_models, folds, y):
    rng = np.random.default_rng([config.SEED, seed, int(level * 1000)])
    s, f = shots, ff
    if name == "noise":
        s, f = add_noise(shots, ff, level, rng)
    elif name == "drop_players":
        f = drop_players(ff, level, rng)
    elif name == "drop_keeper":
        f = drop_keeper(ff, shots["shot_id"].to_numpy(), level, rng)
    feats = build_features(s, f)
    rows = []
    for fm in fold_models:
        p = fm.predict(feats, folds)
        rows.append({"condition": name, "level": level, "seed": seed, "model": fm.kind, "feature_set": fm.fs,
                     "calibration": fm.cal, "trained_on": "clean", **metrics(y, p, folds)})
    return rows


def _noise_trained_fold(kind, fs, params, cal, shots, ff, folds, fold, sigma, test_seeds):
    """Retrain one fold's model on noisy training data (same config), then score noisy test data."""
    from openxg.models import Schema

    rng = np.random.default_rng([config.SEED, 99, int(sigma * 1000), zlib.crc32(fold.encode())])
    tr = folds != fold
    s_noisy, f_noisy = add_noise(shots, ff, sigma, rng)
    feats_tr = build_features(s_noisy, f_noisy)
    schema = Schema.from_frame(feats_tr, FEATURE_SETS[fs])
    X = schema.encode(feats_tr)
    y = shots["is_goal"].to_numpy(bool)
    groups = shots["competition_id"].to_numpy()
    tr_idx = np.flatnonzero(tr)
    oof = _inner_oof(kind, schema, params, X, y, groups, tr_idx, INNER_SPLITS)
    model = make_model(kind, schema, params).fit(X[tr_idx], y[tr_idx])
    calibrator = fit_all(oof, y[tr_idx])[cal]
    te = np.flatnonzero(~tr)
    out = []
    for seed in test_seeds:
        rng_t = np.random.default_rng([config.SEED, seed, int(sigma * 1000)])
        s_t, f_t = add_noise(shots, ff, sigma, rng_t)  # identical test noise to the clean-trained run
        feats_t = build_features(s_t.iloc[te], f_t[f_t["shot_id"].isin(set(shots["shot_id"].iloc[te]))])
        out.append((seed, te, calibrator.transform(model.predict_proba(schema.encode(feats_t)))))
    return out


# ---------------------------------------------------------------- detection error

def detection_error(p: np.ndarray, team_match: np.ndarray, reps: int = DETECTION_REPS) -> pd.DataFrame:
    """Bias and RMSE of team-match xG totals under imperfect shot detection (§7.3)."""
    rng = np.random.default_rng(config.SEED)
    tm, inv = np.unique(team_match, return_inverse=True)
    true_tot = np.bincount(inv, weights=p, minlength=len(tm))
    n_shots = np.bincount(inv, minlength=len(tm))
    natural_sd = float(np.sqrt(np.mean(np.bincount(inv, weights=p * (1 - p), minlength=len(tm)))))
    rank = pd.Series(p).rank(pct=True).to_numpy()
    low_pool = p[p <= np.quantile(p, 0.25)]
    rows = []
    for recall in RECALL:
        for pattern in ("random", "low_xg"):
            if recall == 1.0 and pattern == "low_xg":
                continue
            if pattern == "random":
                miss = np.full(len(p), 1 - recall)
            else:
                w = 1 - rank
                miss = np.clip(w * (1 - recall) / w.mean(), 0, 1)
            for precision in PRECISION:
                diffs = np.empty((reps, len(tm)))
                for r in range(reps):
                    kept = rng.random(len(p)) >= miss
                    det_tot = np.bincount(inv[kept], weights=p[kept], minlength=len(tm))
                    if precision < 1:
                        n_det = np.bincount(inv[kept], minlength=len(tm))
                        n_fp = rng.poisson(n_det * (1 - precision) / precision)
                        fp = rng.choice(low_pool, size=n_fp.sum())
                        det_tot = det_tot + np.bincount(np.repeat(np.arange(len(tm)), n_fp), weights=fp,
                                                        minlength=len(tm))
                    diffs[r] = det_tot - true_tot
                rows.append({
                    "recall": recall, "miss_pattern": pattern, "precision": precision,
                    "bias_per_team_match": float(diffs.mean()),
                    "rmse_per_team_match": float(np.sqrt(np.mean(diffs**2))),
                    "relative_bias": float(diffs.sum(axis=1).mean() / true_tot.sum()),
                    "natural_sd_goals_minus_xg": natural_sd,
                    "mean_true_xg_per_team_match": float(true_tot.mean()),
                    "mean_shots_per_team_match": float(n_shots.mean()),
                })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- main

def run(n_jobs: int = -1) -> None:
    out = config.ROBUSTNESS
    out.mkdir(parents=True, exist_ok=True)
    shots_np, _, _, _ = load_dev()
    all_shots = pd.read_parquet(config.SHOTS_DEV)
    shots = all_shots[~all_shots["is_penalty"]].reset_index(drop=True)
    assert shots["shot_id"].equals(shots_np["shot_id"])
    ff = pd.read_parquet(config.FREEZE_DEV)
    ff = ff[ff["shot_id"].isin(set(shots["shot_id"]))].reset_index(drop=True)
    folds = ev.fold_labels(shots)
    y = shots["is_goal"].to_numpy(bool)
    defaults = json.loads((config.WEIGHTS / "defaults.json").read_text())
    fold_models = [FoldModels(k, s, defaults[f"{k}_{s}"], folds) for k, s in MODELS]

    grid = [("clean", 0.0, 0)]
    grid += [("noise", s, seed) for s in NOISE for seed in range(SEEDS)]
    grid += [("drop_players", q, seed) for q in DROP for seed in range(SEEDS)]
    grid += [("drop_keeper", q, seed) for q in DROP for seed in range(SEEDS)]
    print(f"robustness: {len(grid)} conditions x {len(MODELS)} models")
    rows = Parallel(n_jobs=n_jobs)(delayed(_condition)(c, l, s, shots, ff, fold_models, folds, y) for c, l, s in grid)
    res = pd.DataFrame([r for rr in rows for r in rr])

    # Noise-trained TR (§7.2): each fold retrained on noisy training data with its selected config.
    nt_rows = []
    for kind in ("lgbm", "logreg"):
        fm = next(f for f in fold_models if (f.kind, f.fs) == (kind, "TR"))
        jobs = [(fold, sigma) for sigma in NOISE_TRAINED for fold in fm.models]
        outs = Parallel(n_jobs=n_jobs)(
            delayed(_noise_trained_fold)(kind, "TR", fm.models[fold][2]["model"]["params"], fm.cal, shots, ff, folds,
                                         fold, sigma, range(SEEDS))
            for fold, sigma in jobs)
        for sigma in NOISE_TRAINED:
            for seed in range(SEEDS):
                p = np.empty(len(y))
                for (fold, sg), o in zip(jobs, outs):
                    if sg == sigma:
                        for sd, te, pp in o:
                            if sd == seed:
                                p[te] = pp
                nt_rows.append({"condition": "noise", "level": sigma, "seed": seed, "model": kind, "feature_set": "TR",
                                "calibration": fm.cal, "trained_on": "noisy", **metrics(y, p, folds)})
    res = pd.concat([res, pd.DataFrame(nt_rows)], ignore_index=True)

    # Real camera views on the 360 subset (§7.2): masks and 360-derived broadcast frames.
    cam_rows = []
    if config.FRAMES360_DEV.exists():
        frames = pd.read_parquet(config.FRAMES360_DEV)
        visible = pd.read_parquet(config.VISIBLE360_DEV)
        ids = set(visible.loc[visible["kind"] == "shot", "shot_id"])
        sub = shots["shot_id"].isin(ids).to_numpy()
        s_sub, y_sub, f_sub = shots[sub].reset_index(drop=True), y[sub], folds[sub]
        ff_sub = ff[ff["shot_id"].isin(ids)]
        variants = {
            "360_subset_clean": ff_sub,
            "camera_mask": threesixty.mask_to_visible(ff_sub, visible),
            "broadcast_360_frames": threesixty.freeze_frames_from_360(frames[frames["shot_id"].isin(ids)]),
        }
        dropped = 1 - len(variants["camera_mask"]) / max(len(ff_sub), 1)
        for name, f in variants.items():
            feats = build_features(s_sub, f)
            for fm in fold_models:
                cam_rows.append({"condition": name, "model": fm.kind, "feature_set": fm.fs, "calibration": fm.cal,
                                 "n_shots": int(sub.sum()), "share_ff_players_outside_view": dropped,
                                 "players_per_shot": len(f) / sub.sum(), **metrics(y_sub, fm.predict(feats, f_sub), f_sub)})
    cam = pd.DataFrame(cam_rows)

    res.round(6).to_csv(out / "grid_runs.csv", index=False, lineterminator="\n")
    summary = (res.groupby(["condition", "level", "model", "feature_set", "trained_on"], sort=False)
               .agg(brier=("brier", "mean"), brier_min=("brier", "min"), brier_max=("brier", "max"),
                    log_loss=("log_loss", "mean"), auc=("auc", "mean"),
                    re_alpha=("re_alpha_mean", "mean"), re_beta=("re_beta_mean", "mean"), seeds=("seed", "size"))
               .reset_index())
    summary.round(6).to_csv(out / "grid_summary.csv", index=False, lineterminator="\n")
    if len(cam):
        cam.round(6).to_csv(out / "camera_views.csv", index=False, lineterminator="\n")
    criterion(summary).to_csv(out / "criterion.csv", index=False, lineterminator="\n")

    # Detection error on clean LightGBM-TR predictions (§7.3).
    clean = next(f for f in fold_models if (f.kind, f.fs) == ("lgbm", "TR"))
    p_clean = clean.predict(build_features(shots, ff), folds)
    team_match = (shots["match_id"].astype(str) + "_" + shots["team_id"].astype(str)).to_numpy()
    detection_error(p_clean, team_match).round(5).to_csv(out / "detection_error.csv", index=False, lineterminator="\n")
    figure(summary, out / "robustness.png")
    print(f"wrote {out}")


def criterion(summary: pd.DataFrame) -> pd.DataFrame:
    """Largest level per perturbation where clean-trained TR still beats T0 and keeps beta in [0.9, 1.1]."""
    rows = []
    s = summary[summary["trained_on"] == "clean"]
    t0_clean = s[(s["condition"] == "clean") & (s["feature_set"] == "T0")].set_index("model")["brier"]
    for kind in ("lgbm", "logreg"):
        for cond in ("noise", "drop_players", "drop_keeper"):
            tr = s[(s["condition"] == cond) & (s["model"] == kind) & (s["feature_set"] == "TR")].set_index("level")
            if cond == "noise":
                t0 = s[(s["condition"] == cond) & (s["model"] == kind) & (s["feature_set"] == "T0")].set_index("level")["brier"]
            else:
                t0 = pd.Series(t0_clean[kind], index=tr.index)
            beats = tr["brier"] < t0.reindex(tr.index)
            calib = tr["re_beta"].between(0.9, 1.1)
            ok = tr.index[beats & calib]
            ok_beat = tr.index[beats]
            rows.append({"model": kind, "perturbation": cond,
                         "max_level_beats_T0": float(ok_beat.max()) if len(ok_beat) else 0.0,
                         "max_level_beats_T0_and_beta_ok": float(ok.max()) if len(ok) else 0.0,
                         "levels_tested": ",".join(str(v) for v in tr.index)})
    return pd.DataFrame(rows)


def figure(summary: pd.DataFrame, path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4))
    clean = summary[summary["condition"] == "clean"]
    for ax, cond, xlabel in ((axes[0], "noise", "position noise σ (yd)"),
                             (axes[1], "drop_players", "share of players dropped"),
                             (axes[2], "drop_keeper", "share of keepers dropped")):
        for (kind, fs, trained), g in summary[summary["condition"] == cond].groupby(["model", "feature_set", "trained_on"]):
            if fs == "T0" and cond != "noise":
                continue
            base = clean[(clean["model"] == kind) & (clean["feature_set"] == fs)]
            xs = np.concatenate([[0.0], g["level"].to_numpy()])
            ys = np.concatenate([base["brier"].to_numpy()[:1], g["brier"].to_numpy()])
            style = {"lgbm": "-", "logreg": "--"}[kind]
            color = {"TR": "#2a6fb0", "T0": "#b03a2a"}[fs]
            if trained == "noisy":
                color = "#3a9a4a"
                xs, ys = g["level"].to_numpy(), g["brier"].to_numpy()
            ax.plot(xs, ys, style, color=color, marker="o", ms=3,
                    label=f"{kind} {fs}{' (noise-trained)' if trained == 'noisy' else ''}")
        if cond != "noise":
            for kind, style in (("lgbm", "-"), ("logreg", "--")):
                t0 = clean[(clean["model"] == kind) & (clean["feature_set"] == "T0")]["brier"]
                if len(t0):
                    ax.axhline(float(t0.iloc[0]), color="#b03a2a", ls=style, lw=1, label=f"{kind} T0 (unaffected)")
        ax.set_xlabel(xlabel)
        ax.set_ylabel("pooled LOCO Brier")
    axes[0].legend(fontsize=6.5, frameon=False)
    axes[1].legend(fontsize=6.5, frameon=False)
    fig.suptitle("TR robustness: held-out competitions, inputs perturbed at test time", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)

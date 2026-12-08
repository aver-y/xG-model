"""Sanity checks on the released models and LOCO predictions (preregistration §8). Dev only.

- **Mirror:** every released model gives identical xG for a shot and its mirror image
  (y -> 80 - y, feet swapped). This holds by construction of the features, so the check
  tests the code end to end.
- **xG surfaces:** the T0 models over the attacking third, plus a check that xG never rises
  as a shot moves straight away from goal.
- **Tight angles and long range:** observed rate vs LOCO predictions vs StatsBomb. Davis et
  al. found tight-angle attempts mostly recorded when they scored or were saved.
- **Ray check (reported, not asserted):** move each shot 2 yd straight away from the goal
  centre, keep its freeze frame, recompute the features, and count how often LightGBM-T2 xG
  does not rise.
"""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from openxg import config, evaluation as ev, geometry as geo  # noqa: E402
from openxg.features import mirror  # noqa: E402
from openxg.predict import RELEASED, load, predict_shots  # noqa: E402


def mirror_check(shots: pd.DataFrame, ff: pd.DataFrame) -> pd.DataFrame:
    ms, mf = mirror(shots, ff)
    rows = []
    for model, fs in RELEASED:
        a = predict_shots(shots, ff, model, fs)
        b = predict_shots(ms, mf, model, fs)
        rows.append({"model": model, "feature_set": fs, "shots": len(shots),
                     "max_abs_diff": float(np.max(np.abs(a - b))), "identical": bool(np.array_equal(a, b))})
    return pd.DataFrame(rows)


def surfaces(out) -> pd.DataFrame:
    xs = np.arange(84.25, 120, 0.5)
    ys = np.arange(0.25, 80, 0.5)
    gx, gy = np.meshgrid(xs, ys, indexing="ij")
    grid = pd.DataFrame({"x": gx.ravel(), "y": gy.ravel(), "gender": "male"})
    rows, fig = [], plt.figure(figsize=(9, 3.6))
    for i, model in enumerate(("lgbm", "logreg")):
        p = predict_shots(grid, None, model, "T0").reshape(gx.shape)
        ax = fig.add_subplot(1, 2, i + 1)
        im = ax.imshow(p.T, origin="upper", extent=(xs[0] - 0.25, xs[-1] + 0.25, ys[-1] + 0.25, ys[0] - 0.25),
                       cmap="viridis", vmin=0, vmax=0.6, aspect="equal")
        ax.contour(gx, gy, p, levels=[0.05, 0.1, 0.2, 0.4], colors="white", linewidths=0.6)
        ax.set_title(f"{model} T0 (men)", fontsize=9)
        ax.set_xlabel("x (yd)")
        ax.set_ylabel("y (yd)")
        fig.colorbar(im, ax=ax, fraction=0.035, label="xG")
        # Rays from the goal centre: xG must never rise moving outward.
        rises, total = 0, 0
        for b in np.linspace(-1.45, 1.45, 59):
            r = np.linspace(0.5, 40, 120)
            ray = pd.DataFrame({"x": geo.GOAL_X - r * np.cos(b), "y": geo.GOAL_Y + r * np.sin(b), "gender": "male"})
            ray = ray[(ray["y"] >= 0) & (ray["y"] <= 80)]
            q = predict_shots(ray, None, model, "T0")
            rises += int(np.sum(np.diff(q) > 1e-12))
            total += len(q) - 1
        rows.append({"model": model, "feature_set": "T0", "ray_steps": total, "ray_steps_rising": rises})
    fig.tight_layout()
    fig.savefig(out / "xg_surface_T0.png", dpi=130)
    plt.close(fig)
    return pd.DataFrame(rows)


def regions(shots: pd.DataFrame, feats: pd.DataFrame, sb: np.ndarray) -> pd.DataFrame:
    preds = pd.read_parquet(config.PREDICTIONS_DEV)
    defaults = json.loads((config.WEIGHTS / "defaults.json").read_text())
    y = shots["is_goal"].to_numpy(float)
    cols = {"statsbomb_xg": sb}
    for model, fs in (("lgbm", "T2"), ("lgbm", "T0"), ("logreg", "T0")):
        g = preds[(preds["model"] == model) & (preds["feature_set"] == fs) &
                  (preds["calibration"] == defaults[f"{model}_{fs}"])].set_index("shot_id")
        cols[f"{model}_{fs}"] = g.loc[shots["shot_id"], "p"].to_numpy()
    d, a = feats["distance"].to_numpy(), feats["angle"].to_numpy()
    masks = {
        "tight_angle_lt0.2": a < 0.2,
        "tight_angle_lt0.2_within_12yd": (a < 0.2) & (d <= 12),
        "tight_angle_lt0.1": a < 0.1,
        "long_range_gt30": d > 30,
        "long_range_gt35": d > 35,
        "all": np.ones(len(y), bool),
    }
    rows = []
    for name, m in masks.items():
        lo, hi = ev.wilson(y[m].sum(), m.sum())
        row = {"region": name, "shots": int(m.sum()), "goals": int(y[m].sum()), "observed": float(y[m].mean()),
               "observed_lo": float(lo), "observed_hi": float(hi)}
        row.update({f"mean_{k}": float(v[m].mean()) for k, v in cols.items()})
        rows.append(row)
    return pd.DataFrame(rows)


def ray_check(shots: pd.DataFrame, ff: pd.DataFrame, step: float = 2.0) -> pd.DataFrame:
    xc = geo.clip_x(shots["x"].to_numpy(float))
    y = shots["y"].to_numpy(float)
    d = geo.distance(xc, y)
    moved = shots.copy()
    moved["x"] = xc - step * (geo.GOAL_X - xc) / d
    moved["y"] = y - step * (geo.GOAL_Y - y) / d
    rows = []
    for model, fs in (("lgbm", "T2"), ("lgbm", "TR"), ("lgbm", "T0")):
        a = predict_shots(shots, ff, model, fs)
        b = predict_shots(moved, ff, model, fs)
        rows.append({"model": model, "feature_set": fs, "step_yd": step, "shots": len(shots),
                     "share_not_rising": float(np.mean(b <= a + 1e-12)),
                     "median_change": float(np.median(b - a))})
    return pd.DataFrame(rows)


def run() -> None:
    out = config.SANITY
    out.mkdir(parents=True, exist_ok=True)
    shots = pd.read_parquet(config.SHOTS_DEV)
    shots = shots[~shots["is_penalty"]].reset_index(drop=True)
    ff = pd.read_parquet(config.FREEZE_DEV)
    ff = ff[ff["shot_id"].isin(set(shots["shot_id"]))]
    for model, fs in RELEASED:
        load(model, fs)
    mirror_check(shots, ff).to_csv(out / "mirror.csv", index=False, lineterminator="\n")
    surfaces(out).to_csv(out / "rays_T0.csv", index=False, lineterminator="\n")
    feats = pd.read_parquet(config.FEATURES_DEV).set_index("shot_id").loc[shots["shot_id"]].reset_index()
    sb = pd.read_parquet(config.SBXG_DEV).set_index("shot_id").loc[shots["shot_id"], "statsbomb_xg"].to_numpy(float)
    regions(shots, feats, sb).round(5).to_csv(out / "regions.csv", index=False, lineterminator="\n")
    ray_check(shots, ff).round(5).to_csv(out / "ray_check.csv", index=False, lineterminator="\n")
    print(f"wrote {out}")

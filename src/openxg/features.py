"""Model inputs for feature sets T0, T1, T2 and TR (definitions in ``docs/features.md``).

``build_features`` is a pure function: each output row depends only on that shot's row and
its own freeze-frame rows. Every feature is mirror-invariant (y -> 80 - y with the feet
swapped), so xG is too. T3 columns come from ``openxg.threesixty``.
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd

from openxg import config, geometry as geo

T0 = ["distance", "angle", "is_female"]
T1_EXTRA = [
    "body_part", "inverted_foot", "technique", "shot_type", "play_pattern",
    "assist_type", "assist_style", "assist_height",
    "first_time", "under_pressure", "is_rebound", "secs_since_prev_shot_capped", "goal_diff",
]
POSITION = [
    "gk_present", "gk_dist_to_goal", "gk_dist_to_shot", "gk_offset_from_line", "gk_depth",
    "n_opp_in_triangle", "n_team_in_triangle", "gk_in_triangle",
    *geo.PRESSURE_GROUPS, "nearest_opp_dist", "n_opp_within_5",
    "open_goal_frac",
]
T3_EXTRA = [
    "tri_visible_frac", "box_visible_frac", "n_opp_in_tri_vis", "n_opp_visible", "n_team_visible",
    "kp_frame_present", "kp_n_opp_goal_side", "kp_n_opp_in_box", "kp_box_visible_frac",
]

FEATURE_SETS: dict[str, list[str]] = {
    "T0": T0,
    "T1": T0 + T1_EXTRA,
    "T2": T0 + T1_EXTRA + POSITION,
    "TR": T0 + POSITION,
    "T3": T0 + T1_EXTRA + POSITION + T3_EXTRA,
}
MAIN_SETS = ["T0", "T1", "T2", "TR"]

CATEGORICAL = {"body_part", "technique", "shot_type", "play_pattern", "assist_type", "assist_style", "assist_height"}
BOOLEAN = {
    "is_female", "inverted_foot", "first_time", "under_pressure", "is_rebound",
    "gk_present", "gk_in_triangle", "kp_frame_present",
}
# LightGBM monotone constraints (preregistration §4.3): xG falls with distance, rises with angle.
MONOTONE = {"distance": -1, "angle": 1}

BODY_PART = {"Right Foot": "Foot", "Left Foot": "Foot", "Head": "Head", "Other": "Other"}
SECS_CAP = 30.0
GOAL_DIFF_CAP = 3
FLOAT_DECIMALS = 6


def _cat(s: pd.Series) -> pd.Series:
    return s.astype(object).where(s.notna(), "none").astype(str)


def shot_level(shots: pd.DataFrame) -> pd.DataFrame:
    """T0 and T1 columns: functions of the shot row alone."""
    x, y = shots["x"].to_numpy(float), shots["y"].to_numpy(float)
    raw_bp = shots["body_part"]
    out = pd.DataFrame({
        "shot_id": shots["shot_id"].to_numpy(),
        "distance": geo.distance(x, y),
        "angle": geo.angle(x, y),
        "is_female": (shots["gender"] == "female").to_numpy(),
        "body_part": _cat(raw_bp.map(BODY_PART).where(raw_bp.notna(), None)).to_numpy(),
        "inverted_foot": (((raw_bp == "Right Foot") & (shots["y"] < geo.GOAL_Y))
                          | ((raw_bp == "Left Foot") & (shots["y"] > geo.GOAL_Y))).to_numpy(),
    })
    for c in ("technique", "shot_type", "play_pattern", "assist_type", "assist_style", "assist_height"):
        out[c] = _cat(shots[c]).to_numpy()
    out["first_time"] = shots["first_time"].astype(bool).to_numpy()
    out["under_pressure"] = shots["under_pressure"].astype(bool).to_numpy()
    out["is_rebound"] = shots["prev_shot_same_possession"].astype(bool).to_numpy()
    secs = shots["secs_since_prev_shot"].astype(float).fillna(SECS_CAP).clip(0.0, SECS_CAP)
    out["secs_since_prev_shot_capped"] = secs.to_numpy()
    gd = (shots["team_score_before"] - shots["opp_score_before"]).clip(-GOAL_DIFF_CAP, GOAL_DIFF_CAP)
    out["goal_diff"] = gd.astype(float).to_numpy()
    return out


def position_level(shots: pd.DataFrame, freeze_frames: pd.DataFrame) -> pd.DataFrame:
    """Position features from each shot's own event freeze frame."""
    n = len(shots)
    sx = geo.clip_x(shots["x"].to_numpy(float))
    sy = shots["y"].to_numpy(float)
    dist = geo.distance(sx, sy)

    pos = pd.Series(np.arange(n), index=shots["shot_id"].to_numpy())
    ff = freeze_frames[freeze_frames["shot_id"].isin(pos.index)]
    idx = pos.loc[ff["shot_id"].to_numpy()].to_numpy()
    px, py = ff["x"].to_numpy(float), ff["y"].to_numpy(float)
    team = ff["teammate"].to_numpy(bool)
    opp = ~team
    keeper = ff["is_keeper"].to_numpy(bool) & opp
    ox, oy = sx[idx], sy[idx]

    # Goalkeeper: the opposing keeper nearest the goal centre; fallback keeper at (120, 40).
    gx, gy = np.full(n, geo.GOAL_X), np.full(n, geo.GOAL_Y)
    present = np.zeros(n, dtype=bool)
    if keeper.any():
        k_idx, kx, ky = idx[keeper], px[keeper], py[keeper]
        order = np.lexsort((np.hypot(geo.GOAL_X - kx, geo.GOAL_Y - ky), k_idx))
        k_idx, kx, ky = k_idx[order], kx[order], ky[order]
        first = np.concatenate([[True], k_idx[1:] != k_idx[:-1]])
        gx[k_idx[first]], gy[k_idx[first]] = kx[first], ky[first]
        present[k_idx[first]] = True
    gk_line = np.where(present, geo.point_line_distance(gx, gy, sx, sy, geo.GOAL_X, geo.GOAL_Y), 0.0)

    tri = geo.in_triangle(px, py, ox, oy)
    out = pd.DataFrame({
        "shot_id": shots["shot_id"].to_numpy(),
        "gk_present": present,
        "gk_dist_to_goal": np.hypot(geo.GOAL_X - gx, geo.GOAL_Y - gy),
        "gk_dist_to_shot": np.where(present, np.hypot(gx - sx, gy - sy), dist),
        "gk_offset_from_line": gk_line,
        "gk_depth": geo.GOAL_X - gx,
        "n_opp_in_triangle": np.bincount(idx[tri & opp & ~keeper], minlength=n).astype(float),
        "n_team_in_triangle": np.bincount(idx[tri & team], minlength=n).astype(float),
        "gk_in_triangle": present & geo.in_triangle(gx, gy, sx, sy),
    })

    # Pressure (after Gu et al. 2024): opponents incl. keeper, eight sectors folded to five
    # groups. Distances are snapped before the 5-yd thresholds so that a player at exactly
    # 5 yd counts the same way as its mirror image (Amendment 2).
    d = np.round(np.hypot(px - ox, py - oy), geo.SNAP_DECIMALS)
    near = opp & (d < geo.PRESSURE_RADIUS)
    group = geo.pressure_group(px[near], py[near], ox[near], oy[near])
    weight = 1.0 - d[near] / geo.PRESSURE_RADIUS
    for g, name in enumerate(geo.PRESSURE_GROUPS):
        m = group == g
        out[name] = np.bincount(idx[near][m], weights=weight[m], minlength=n)
    nearest = np.full(n, geo.NEAREST_CAP)
    np.minimum.at(nearest, idx[opp], np.minimum(d[opp], geo.NEAREST_CAP))
    out["nearest_opp_dist"] = nearest
    out["n_opp_within_5"] = np.bincount(idx[opp & (d <= geo.PRESSURE_RADIUS)], minlength=n).astype(float)

    out["open_goal_frac"] = geo.open_goal_fraction(idx, px, py, sx, sy, n)
    return out


def round_floats(df: pd.DataFrame) -> pd.DataFrame:
    """Round every float feature to ``FLOAT_DECIMALS`` (Amendment 2).

    A mirrored shot reproduces the geometry only to ~1e-14, because y and 80 - y are not
    exact mirrors in binary. Trees can split between training values that differ by one
    rounding unit, so that noise flipped a branch for 0.3% of shots. Rounding to a micro-yard
    (or micro-radian) makes mirror images identical, and the model loses nothing.
    """
    out = df.copy()
    for c in out.columns:
        if out[c].dtype == np.float64:
            out[c] = out[c].round(FLOAT_DECIMALS)
    return out


def build_features(shots: pd.DataFrame, freeze_frames: pd.DataFrame) -> pd.DataFrame:
    """One row per shot in input order: ``shot_id`` then every T0-T2/TR feature."""
    a = shot_level(shots)
    b = position_level(shots, freeze_frames)
    out = pd.concat([a, b.drop(columns="shot_id")], axis=1)
    cols = ["shot_id"] + list(dict.fromkeys(FEATURE_SETS["T2"]))
    return round_floats(out[cols])


def mirror(shots: pd.DataFrame, freeze_frames: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Mirror shots and freeze frames across y = 40, swapping the feet."""
    s = shots.copy()
    s["y"] = geo.mirror_y(s["y"])
    s["body_part"] = s["body_part"].replace({"Right Foot": "Left Foot", "Left Foot": "Right Foot"})
    f = freeze_frames.copy()
    f["y"] = geo.mirror_y(f["y"])
    return s, f


def summary(features: pd.DataFrame, shots: pd.DataFrame) -> pd.DataFrame:
    """Dev-only sanity table: per numeric/bool feature, range and goal rate by decile."""
    keep = ~shots["is_penalty"].to_numpy()
    f, goal = features[keep], shots["is_goal"].to_numpy()[keep]
    rows = []
    for c in FEATURE_SETS["T2"]:
        if c in CATEGORICAL:
            continue
        v = f[c].astype(float).to_numpy()
        row = {"feature": c, "mean": v.mean(), "min": v.min(), "max": v.max(),
               "share_nonzero": (v != 0).mean(), "n_unique": len(np.unique(v))}
        if c in BOOLEAN or row["n_unique"] <= 2:
            row["goal_rate_false"] = goal[v == 0].mean() if (v == 0).any() else np.nan
            row["goal_rate_true"] = goal[v != 0].mean() if (v != 0).any() else np.nan
        else:
            dec = pd.qcut(pd.Series(v).rank(method="first"), 10, labels=False).to_numpy()
            for k in range(10):
                row[f"goal_rate_d{k + 1}"] = goal[dec == k].mean()
        rows.append(row)
    return pd.DataFrame(rows).round(4)


def write_features() -> None:
    """Build dev features (plus the dev summary) and the locked test features.

    This is a pipeline builder, the one place outside ``build.py`` allowed to read
    ``data/locked/``: it transforms the test tables into another locked file and prints
    only a row count.
    """
    t = time.perf_counter()
    shots = pd.read_parquet(config.SHOTS_DEV)
    feats = build_features(shots, pd.read_parquet(config.FREEZE_DEV))
    feats.to_parquet(config.FEATURES_DEV, index=False)
    config.REPORTS.mkdir(parents=True, exist_ok=True)
    summary(feats, shots).to_csv(config.REPORTS / "features_summary.csv", index=False, lineterminator="\n")
    print(f"dev features: {len(feats)} rows x {feats.shape[1] - 1} features -> {config.FEATURES_DEV}")

    test = build_features(pd.read_parquet(config.SHOTS_TEST), pd.read_parquet(config.FREEZE_TEST))
    test.to_parquet(config.FEATURES_TEST, index=False)
    print(f"test features: {len(test)} rows (locked)")
    print(f"features built in {time.perf_counter() - t:.1f}s")

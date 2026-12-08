"""Is team xG a more stable metric than goals? (preregistration §8; Davis et al. 2024)

For each multi-team season, the matches of every team-season with at least 10 matches are
split by date into a first and a last half. Per-match averages are compared across halves:

- **reliability:** corr(first half, second half) of the same metric;
- **predictiveness:** first-half xG difference vs first-half goal difference as predictors
  of second-half goal difference.

Everything is non-penalty. xG comes from out-of-competition LOCO predictions, so no model
saw the season it is scoring. CIs come from resampling team-seasons.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from openxg import config

MIN_MATCHES = 10
N_BOOT = 2000


def team_matches(shots: pd.DataFrame, p: np.ndarray, matches: pd.DataFrame) -> pd.DataFrame:
    """One row per (match, team): non-penalty xG and goals, for and against."""
    s = shots.assign(p=p)
    per = s.groupby(["match_id", "team_id"]).agg(xg=("p", "sum"), goals=("is_goal", "sum")).reset_index()
    m = matches[["match_id", "competition_id", "season_id", "match_date", "home_team_id", "away_team_id",
                 "single_team_season"]]
    rows = pd.concat([
        m.rename(columns={"home_team_id": "team_id", "away_team_id": "opp_id"}),
        m.rename(columns={"away_team_id": "team_id", "home_team_id": "opp_id"}),
    ])
    rows = rows.merge(per, on=["match_id", "team_id"], how="left")
    opp = per.rename(columns={"team_id": "opp_id", "xg": "xg_against", "goals": "goals_against"})
    rows = rows.merge(opp, on=["match_id", "opp_id"], how="left")
    return rows.rename(columns={"xg": "xg_for", "goals": "goals_for"}).fillna(
        {"xg_for": 0.0, "goals_for": 0, "xg_against": 0.0, "goals_against": 0})


def halves(tm: pd.DataFrame) -> pd.DataFrame:
    """Per team-season: per-match averages in the first and last floor(n/2) matches by date."""
    tm = tm[~tm["single_team_season"]].sort_values(["competition_id", "season_id", "team_id", "match_date", "match_id"])
    out = []
    for key, g in tm.groupby(["competition_id", "season_id", "team_id"], sort=False):
        n = len(g)
        if n < MIN_MATCHES:
            continue
        h = n // 2
        a, b = g.iloc[:h], g.iloc[n - h:]
        row = dict(zip(["competition_id", "season_id", "team_id"], key))
        row["matches"] = n
        for name, part in (("1", a), ("2", b)):
            for c in ("xg_for", "xg_against", "goals_for", "goals_against"):
                row[f"{c}_{name}"] = part[c].mean()
            row[f"xgd_{name}"] = row[f"xg_for_{name}"] - row[f"xg_against_{name}"]
            row[f"gd_{name}"] = row[f"goals_for_{name}"] - row[f"goals_against_{name}"]
        out.append(row)
    return pd.DataFrame(out)


COMPARISONS = {
    # name: (x column, y column)
    "reliability_xg_for": ("xg_for_1", "xg_for_2"),
    "reliability_goals_for": ("goals_for_1", "goals_for_2"),
    "reliability_xg_against": ("xg_against_1", "xg_against_2"),
    "reliability_goals_against": ("goals_against_1", "goals_against_2"),
    "reliability_xg_diff": ("xgd_1", "xgd_2"),
    "reliability_goal_diff": ("gd_1", "gd_2"),
    "predict_gd2_from_xgd1": ("xgd_1", "gd_2"),
    "predict_gd2_from_gd1": ("gd_1", "gd_2"),
}
PAIRED = [("reliability_xg_for", "reliability_goals_for"), ("reliability_xg_against", "reliability_goals_against"),
          ("reliability_xg_diff", "reliability_goal_diff"), ("predict_gd2_from_xgd1", "predict_gd2_from_gd1")]


def _corr(df, x, y) -> float:
    return float(np.corrcoef(df[x], df[y])[0, 1])


def correlations(h: pd.DataFrame, source: str) -> pd.DataFrame:
    rng = np.random.default_rng(config.SEED)
    idx = rng.integers(0, len(h), size=(N_BOOT, len(h)))
    point = {k: _corr(h, x, y) for k, (x, y) in COMPARISONS.items()}
    reps = {k: np.array([_corr(h.iloc[i], x, y) for i in idx]) for k, (x, y) in COMPARISONS.items()}
    rows = [{"source": source, "statistic": k, "r": v, "lo": float(np.quantile(reps[k], 0.025)),
             "hi": float(np.quantile(reps[k], 0.975)), "team_seasons": len(h)} for k, v in point.items()]
    for a, b in PAIRED:
        d = reps[a] - reps[b]
        rows.append({"source": source, "statistic": f"{a} - {b}", "r": point[a] - point[b],
                     "lo": float(np.quantile(d, 0.025)), "hi": float(np.quantile(d, 0.975)), "team_seasons": len(h)})
    return pd.DataFrame(rows)


def run() -> None:
    out = config.STABILITY
    out.mkdir(parents=True, exist_ok=True)
    shots = pd.read_parquet(config.SHOTS_DEV)
    shots = shots[~shots["is_penalty"]].reset_index(drop=True)
    matches = pd.read_parquet(config.MATCHES)
    matches = matches[matches["match_id"].isin(set(shots["match_id"]))]
    defaults = json.loads((config.WEIGHTS / "defaults.json").read_text())
    preds = pd.read_parquet(config.PREDICTIONS_DEV)
    cal = defaults["lgbm_T2"]
    ours = preds[(preds["model"] == "lgbm") & (preds["feature_set"] == "T2") & (preds["calibration"] == cal)]
    p_ours = ours.set_index("shot_id").loc[shots["shot_id"], "p"].to_numpy()
    p_sb = pd.read_parquet(config.SBXG_DEV).set_index("shot_id").loc[shots["shot_id"], "statsbomb_xg"].to_numpy(float)
    tables = []
    for source, p in ((f"lgbm_T2_{cal}", p_ours), ("statsbomb_xg", p_sb)):
        h = halves(team_matches(shots, p, matches))
        tables.append(correlations(h, source))
    res = pd.concat(tables, ignore_index=True).round(4)
    res.to_csv(out / "split_half.csv", index=False, lineterminator="\n")
    seasons = halves(team_matches(shots, p_ours, matches)).groupby(["competition_id", "season_id"]).size()
    seasons.rename("team_seasons").reset_index().to_csv(out / "seasons_used.csv", index=False, lineterminator="\n")
    print(res.to_string(index=False))

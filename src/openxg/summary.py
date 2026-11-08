"""Week-1 sanity summary, per leave-one-out fold (competition_id). Dev data only."""

from __future__ import annotations

import pandas as pd

from openxg import config
from openxg.io import load_matches, load_shots


def week1_summary() -> pd.DataFrame:
    shots = load_shots()
    matches = load_matches()
    names = matches.groupby("competition_id")["competition_name"].first()
    shots = shots.assign(np=~shots["is_penalty"])
    np_shots = shots[shots["np"]]

    g = np_shots.groupby("competition_id")
    out = pd.DataFrame({
        "competition": names,
        "gender": matches.groupby("competition_id")["gender"].first(),
        "matches": shots.groupby("competition_id")["match_id"].nunique(),
        "np_shots": g.size(),
        "np_goals": g["is_goal"].sum(),
        "np_conversion": g["is_goal"].mean(),
        "pct_freeze_frame": g["has_freeze_frame"].mean(),
        "pct_x_lt_60": g["x"].apply(lambda x: (x < 60).mean()),
        "penalties": shots[shots["is_penalty"]].groupby("competition_id").size(),
        "penalty_conversion": shots[shots["is_penalty"]].groupby("competition_id")["is_goal"].mean(),
    }).dropna(subset=["np_shots"])
    total = pd.DataFrame([{
        "competition": "ALL (dev)",
        "gender": "",
        "matches": shots["match_id"].nunique(),
        "np_shots": len(np_shots),
        "np_goals": np_shots["is_goal"].sum(),
        "np_conversion": np_shots["is_goal"].mean(),
        "pct_freeze_frame": np_shots["has_freeze_frame"].mean(),
        "pct_x_lt_60": (np_shots["x"] < 60).mean(),
        "penalties": shots["is_penalty"].sum(),
        "penalty_conversion": shots.loc[shots["is_penalty"], "is_goal"].mean(),
    }], index=pd.Index(["all"], name="competition_id"))
    out.index.name = "competition_id"
    out = pd.concat([out.astype({"matches": int, "np_shots": int, "np_goals": int}), total])
    out = out.fillna({"penalties": 0}).astype({"penalties": int}).round(4)
    config.REPORTS.mkdir(parents=True, exist_ok=True)
    out.to_csv(config.REPORTS / "week1_summary.csv", lineterminator="\n")
    return out

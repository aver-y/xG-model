"""Match manifest and the locked final-test split.

The split is decided from competitions and match metadata alone, before any shot
is read. ``splits/final_test.csv`` is committed and is the source of truth after
that; ``write_final_test_split`` refuses to change it silently.

Leave-one-competition-out folds use ``competition_id`` with all of its dev
seasons pooled (La Liga is one fold, not 17). Euro 2020 (55/43) and Women's Euro
2022 (53/106) stay in dev while their 2024 and 2025 editions are in the test set.
"""

from __future__ import annotations

import json

import pandas as pd

from openxg import config

# (competition_id, season_id): set aside before fitting any model, used once at the end.
FINAL_TEST_SEASONS = {
    (1267, 107): "African Cup of Nations 2023",
    (55, 282): "UEFA Euro 2024",
    (223, 282): "Copa America 2024",
    (53, 315): "UEFA Women's Euro 2025",
}

# A season counts as single-team when one team plays in at least this share of its matches
# (Barcelona's La Liga seasons, Arsenal 2003/04, Leverkusen 2023/24, the one-match finals, ...).
# At DATA_VERSION the shares jump from 0.36 (NWSL 2018) to 0.83 (WC 1974, Netherlands), so any
# threshold in that gap gives the same flags.
SINGLE_TEAM_SHARE = 0.75

SPLIT_COLUMNS = ["match_id", "competition_id", "season_id", "competition_name", "season_name", "match_date"]


def build_matches() -> pd.DataFrame:
    competitions = json.loads((config.RAW / "competitions.json").read_text(encoding="utf-8"))
    rows = []
    for comp in competitions:
        path = config.RAW / "matches" / str(comp["competition_id"]) / f"{comp['season_id']}.json"
        for m in json.loads(path.read_text(encoding="utf-8")):
            rows.append({
                "match_id": m["match_id"],
                "competition_id": comp["competition_id"],
                "season_id": comp["season_id"],
                "competition_name": comp["competition_name"],
                "season_name": comp["season_name"],
                "gender": comp["competition_gender"],
                "international": comp["competition_international"],
                "match_date": m["match_date"],
                "kick_off": m.get("kick_off"),
                "home_team_id": m["home_team"]["home_team_id"],
                "home_team": m["home_team"]["home_team_name"],
                "away_team_id": m["away_team"]["away_team_id"],
                "away_team": m["away_team"]["away_team_name"],
                "home_score": m["home_score"],
                "away_score": m["away_score"],
                "match_status": m.get("match_status"),
                "has_360": m.get("match_status_360") == "available",
                "has_events": (config.RAW / "events" / f"{m['match_id']}.json").exists(),
            })
    df = pd.DataFrame(rows).sort_values("match_id", kind="stable").reset_index(drop=True)
    if df["match_id"].duplicated().any():
        dupes = df.loc[df["match_id"].duplicated(keep=False), ["match_id", "competition_id", "season_id"]]
        raise ValueError(f"match_id appears in more than one competition-season:\n{dupes}")

    seasons = df.groupby(["competition_id", "season_id"])
    df["season_n_matches"] = seasons["match_id"].transform("size")
    top = _top_team_share(df)
    df = df.merge(top, on=["competition_id", "season_id"], how="left")
    df["single_team_season"] = df["season_top_team_share"] >= SINGLE_TEAM_SHARE
    df["is_final_test"] = [
        (c, s) in FINAL_TEST_SEASONS for c, s in zip(df["competition_id"], df["season_id"])
    ]
    return df


def _top_team_share(df: pd.DataFrame) -> pd.DataFrame:
    long = pd.concat([
        df[["competition_id", "season_id", "match_id", "home_team"]].rename(columns={"home_team": "team"}),
        df[["competition_id", "season_id", "match_id", "away_team"]].rename(columns={"away_team": "team"}),
    ])
    counts = long.groupby(["competition_id", "season_id", "team"]).size().rename("n").reset_index()
    n_matches = df.groupby(["competition_id", "season_id"]).size().rename("total")
    counts = counts.join(n_matches, on=["competition_id", "season_id"])
    counts = counts.sort_values(["competition_id", "season_id", "n", "team"], ascending=[True, True, False, True])
    top = counts.groupby(["competition_id", "season_id"]).head(1)
    return pd.DataFrame({
        "competition_id": top["competition_id"],
        "season_id": top["season_id"],
        "season_top_team": top["team"],
        "season_top_team_share": top["n"] / top["total"],
    })


def write_matches() -> pd.DataFrame:
    df = build_matches()
    config.PROCESSED.mkdir(parents=True, exist_ok=True)
    df.to_parquet(config.MATCHES, index=False)
    return df


def final_test_split(matches: pd.DataFrame) -> pd.DataFrame:
    return (
        matches.loc[matches["is_final_test"], SPLIT_COLUMNS]
        .sort_values("match_id", kind="stable")
        .reset_index(drop=True)
    )


def write_final_test_split(matches: pd.DataFrame, force: bool = False) -> pd.DataFrame:
    split = final_test_split(matches)
    if config.FINAL_TEST_CSV.exists() and not force:
        existing = pd.read_csv(config.FINAL_TEST_CSV)
        if not existing.equals(split.astype(existing.dtypes.to_dict())):
            raise RuntimeError(
                f"{config.FINAL_TEST_CSV} is committed and differs from the rebuilt split. "
                "The test set must not move; investigate, or pass --force if this is deliberate."
            )
        return existing
    config.SPLITS.mkdir(parents=True, exist_ok=True)
    split.to_csv(config.FINAL_TEST_CSV, index=False, lineterminator="\n")
    return split


def final_test_ids() -> set[int]:
    return set(pd.read_csv(config.FINAL_TEST_CSV)["match_id"].astype(int))

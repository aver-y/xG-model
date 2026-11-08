"""Build the shot, freeze-frame and StatsBomb-xG tables for every match.

Each match is parsed once with kloppy and cached as parquet. The cache directory is
keyed by the data version, the kloppy version and the source of ``shots.py``, so
changing the extraction code rebuilds everything and nothing stale is reused.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable
from pathlib import Path

import kloppy
import pandas as pd
from joblib import Parallel, delayed
from kloppy import statsbomb

from openxg import config, shots
from openxg.matches import final_test_ids

META_KEYS = ["match_id", "competition_id", "season_id", "gender", "home_team_id", "away_team_id"]


def cache_dir() -> Path:
    h = hashlib.sha256()
    h.update(config.data_version().encode())
    h.update(kloppy.__version__.encode())
    h.update(Path(shots.__file__).read_bytes())
    return config.CACHE / h.hexdigest()[:16]


def load_events(match_id: int) -> list:
    dataset = statsbomb.load(
        event_data=str(config.RAW / "events" / f"{match_id}.json"),
        lineup_data=str(config.RAW / "lineups" / f"{match_id}.json"),
        coordinates="statsbomb",
    )
    return list(dataset.events)


def process_match(meta: dict, out: Path) -> None:
    mid = meta["match_id"]
    if (out / f"{mid}.goals.json").exists():  # written last, so its presence means complete
        return
    events = load_events(mid)
    shots.shots_from_events(events, meta).to_parquet(out / f"{mid}.shots.parquet", index=False)
    shots.freeze_frames_from_events(events).to_parquet(out / f"{mid}.ff.parquet", index=False)
    shots.statsbomb_xg_from_events(events).to_parquet(out / f"{mid}.sbxg.parquet", index=False)
    goals = shots.match_goals(events, meta)
    (out / f"{mid}.goals.json").write_text(json.dumps({str(k): v for k, v in goals.items()}))


def _concat(out: Path, match_ids: Iterable[int], suffix: str) -> pd.DataFrame:
    frames = [pd.read_parquet(out / f"{mid}.{suffix}.parquet") for mid in match_ids]
    frames = [f for f in frames if len(f)]
    return pd.concat(frames, ignore_index=True)


def _write(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.reset_index(drop=True).to_parquet(path, index=False)


def score_mismatches(matches: pd.DataFrame, out: Path) -> pd.DataFrame:
    """Matches where shot goals + own goals (periods 1-4) differ from matches.json."""
    rows = []
    for m in matches.itertuples():
        tally = json.loads((out / f"{m.match_id}.goals.json").read_text())
        home, away = tally[str(m.home_team_id)], tally[str(m.away_team_id)]
        home_goals = home["shot_goals"] + home["own_goals_for"]
        away_goals = away["shot_goals"] + away["own_goals_for"]
        if (home_goals, away_goals) != (m.home_score, m.away_score):
            rows.append({
                "match_id": m.match_id, "competition_id": m.competition_id, "season_id": m.season_id,
                "home_score": m.home_score, "away_score": m.away_score,
                "events_home": home_goals, "events_away": away_goals,
            })
    return pd.DataFrame(rows, columns=["match_id", "competition_id", "season_id", "home_score",
                                       "away_score", "events_home", "events_away"])


def build(n_jobs: int = -1) -> None:
    matches = pd.read_parquet(config.MATCHES)
    missing = matches.loc[~matches["has_events"], "match_id"].tolist()
    if missing:
        raise RuntimeError(f"{len(missing)} matches have no event file, e.g. {missing[:5]}")

    out = cache_dir()
    out.mkdir(parents=True, exist_ok=True)
    metas = matches[META_KEYS].to_dict("records")
    todo = [m for m in metas if not (out / f"{m['match_id']}.goals.json").exists()]
    print(f"{len(metas)} matches, {len(todo)} to parse (cache: {out})")
    Parallel(n_jobs=n_jobs, verbose=5 if todo else 0)(delayed(process_match)(m, out) for m in todo)

    test_ids = final_test_ids()
    unknown = test_ids - set(matches["match_id"])
    if unknown:
        raise RuntimeError(f"final_test.csv lists matches not in the manifest: {sorted(unknown)[:5]}")
    is_test = matches["match_id"].isin(test_ids)
    dev, test = matches.loc[~is_test], matches.loc[is_test]

    for part, outputs in (
        (dev, (config.SHOTS_DEV, config.FREEZE_DEV, config.SBXG_DEV)),
        (test, (config.SHOTS_TEST, config.FREEZE_TEST, config.SBXG_TEST)),
    ):
        ids = part["match_id"].tolist()
        for suffix, path in zip(("shots", "ff", "sbxg"), outputs):
            _write(_concat(out, ids, suffix), path)

    config.REPORTS.mkdir(parents=True, exist_ok=True)
    dev_bad = score_mismatches(dev, out)
    dev_bad.to_csv(config.REPORTS / "label_mismatches.csv", index=False, lineterminator="\n")
    # Test-set mismatches are listed by id only, inside the locked folder.
    test_bad = score_mismatches(test, out)[["match_id"]]
    test_bad.to_csv(config.LOCKED / "label_mismatches_test.csv", index=False, lineterminator="\n")
    print(f"label mismatches: {len(dev_bad)} dev (see reports/label_mismatches.csv), {len(test_bad)} test")

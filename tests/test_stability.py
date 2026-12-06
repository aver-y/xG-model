"""Team-xG split-half stability (preregistration §8)."""

import numpy as np
import pandas as pd
import pytest

from openxg import stability


def test_stability_halves():
    rows = []
    for team in (1, 2):
        for k in range(11):
            rows.append({"match_id": team * 100 + k, "competition_id": 1, "season_id": 1, "team_id": team,
                         "match_date": f"2020-01-{k + 1:02d}", "single_team_season": False,
                         "xg_for": float(k), "goals_for": k, "xg_against": 1.0, "goals_against": 1})
    h = stability.halves(pd.DataFrame(rows)).set_index("team_id")
    assert len(h) == 2 and (h["matches"] == 11).all()
    assert h.loc[1, "xg_for_1"] == pytest.approx(np.mean(range(5)))       # first 5 matches
    assert h.loc[1, "xg_for_2"] == pytest.approx(np.mean(range(6, 11)))   # last 5; the middle one is dropped
    assert h.loc[1, "gd_2"] == pytest.approx(np.mean(range(6, 11)) - 1)


def test_stability_skips_single_team_and_short_seasons():
    rows = [{"match_id": k, "competition_id": 1, "season_id": 1, "team_id": 1, "match_date": f"2020-01-{k + 1:02d}",
             "single_team_season": st, "xg_for": 0.0, "goals_for": 0, "xg_against": 0.0, "goals_against": 0}
            for st, n in ((True, 30),) for k in range(n)]
    rows += [{**r, "team_id": 2, "single_team_season": False} for r in rows[:9]]
    assert stability.halves(pd.DataFrame(rows)).empty

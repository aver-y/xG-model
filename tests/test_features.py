"""Feature contract, purity, mirror invariance and determinism (docs/features.md)."""

import numpy as np
import pandas as pd
import pytest

from openxg import config
from openxg.features import (
    BOOLEAN, CATEGORICAL, FEATURE_SETS, MAIN_SETS, MONOTONE, build_features, mirror,
)
from openxg.shots import FORBIDDEN_COLUMNS

from conftest import requires_built

IDS = {"shot_id", "match_id", "competition_id", "season_id", "team_id", "player_id", "is_goal", "statsbomb_xg"}


def test_feature_set_contract():
    sets = {k: set(v) for k, v in FEATURE_SETS.items()}
    assert sets["TR"] == sets["T0"] | (sets["T2"] - sets["T1"])
    assert sets["T0"] < sets["T1"] < sets["T2"] < sets["T3"]
    for name, cols in FEATURE_SETS.items():
        assert "is_female" in cols, name
        assert len(cols) == len(set(cols)), name
        assert not set(cols) & (IDS | FORBIDDEN_COLUMNS), name
    assert set(MONOTONE) <= set(FEATURE_SETS["T0"])
    # Location enters only through distance and angle, so the monotone constraints mean something.
    assert not {"x", "y", "abs_y_offset"} & set().union(*sets.values())


def _cols():
    return list(dict.fromkeys(FEATURE_SETS["T2"]))


def test_no_nan_and_dtypes(fixture_tables):
    shots, ff = fixture_tables
    f = build_features(shots, ff)
    assert f["shot_id"].tolist() == shots["shot_id"].tolist()
    np_rows = ~shots["is_penalty"].to_numpy()
    for c in _cols():
        col = f[c]
        if c in CATEGORICAL:
            assert col.map(type).eq(str).all(), c
        elif c in BOOLEAN:
            assert col.dtype == bool, c
        else:
            assert col.dtype == np.float64, c
            assert not col[np_rows].isna().any(), c


def test_mirror_invariance(fixture_tables):
    """y -> 80 - y with the feet swapped leaves every feature *bit-identical* (preregistration §2,
    Amendment 2): not just close, because trees can split between values one ulp apart."""
    shots, ff = fixture_tables
    a = build_features(shots, ff)
    b = build_features(*mirror(shots, ff))
    for c in _cols():
        assert a[c].equals(b[c]), c


@requires_built
def test_mirror_invariance_on_every_dev_shot():
    shots = pd.read_parquet(config.SHOTS_DEV)
    ff = pd.read_parquet(config.FREEZE_DEV)
    a = build_features(shots, ff)
    b = build_features(*mirror(shots, ff))
    diffs = {c: int((a[c] != b[c]).sum()) for c in _cols() if not a[c].equals(b[c])}
    assert not diffs, f"features differ between shots and their mirror images: {diffs}"


def test_mirror_invariance_at_threshold_boundaries():
    """A defender exactly 5 yd away, and one exactly on a pressure-sector boundary, count
    identically for a shot and its mirror image."""
    import math

    sx, sy = 100.05, 30.05
    shots = pd.DataFrame({
        "shot_id": ["s"], "x": [sx], "y": [sy], "body_part": ["Right Foot"], "gender": "male",
        "technique": "Normal", "shot_type": "Open Play", "play_pattern": "Regular Play",
        "assist_type": None, "assist_style": None, "assist_height": None, "first_time": False,
        "under_pressure": False, "prev_shot_same_possession": False, "secs_since_prev_shot": np.nan,
        "team_score_before": 0, "opp_score_before": 0,
    })
    to_goal = math.atan2(40 - sy, 120 - sx)
    edge = to_goal + math.pi / 8  # exactly between the front and front-diagonal sectors
    ff = pd.DataFrame({
        "shot_id": ["s", "s"],
        "x": [sx + 3.0, sx + 2 * math.cos(edge)],
        "y": [sy + 4.0, sy + 2 * math.sin(edge)],
        "teammate": [False, False], "is_keeper": [False, False],
    })
    a = build_features(shots, ff)
    b = build_features(*mirror(shots, ff))
    for c in _cols():
        assert a[c].equals(b[c]), c
    assert a.loc[0, "n_opp_within_5"] == 2


def test_purity_single_shot_equals_full_build(fixture_tables):
    shots, ff = fixture_tables
    full = build_features(shots, ff).set_index("shot_id")
    sample = shots.sample(60, random_state=0)
    for _, row in sample.iterrows():
        alone = build_features(row.to_frame().T.astype(shots.dtypes.to_dict()), ff[ff["shot_id"] == row["shot_id"]])
        pd.testing.assert_series_equal(alone.set_index("shot_id").iloc[0], full.loc[row["shot_id"]],
                                       check_names=False, check_dtype=False)


def test_other_shots_frames_do_not_leak(fixture_tables):
    shots, ff = fixture_tables
    base = build_features(shots, ff).set_index("shot_id")
    target = shots["shot_id"].iloc[10]
    moved = ff.copy()
    other = moved["shot_id"] != target
    moved.loc[other, "x"] = 119.0  # pile every other shot's players onto the goal line
    moved.loc[other, "y"] = 40.0
    after = build_features(shots, moved).set_index("shot_id")
    pd.testing.assert_series_equal(base.loc[target], after.loc[target])


def test_deterministic(fixture_tables):
    shots, ff = fixture_tables
    assert build_features(shots, ff).equals(build_features(shots, ff))


def test_inverted_foot():
    shots = pd.DataFrame({
        "shot_id": list("abcd"), "x": [110.0] * 4, "y": [30.0, 50.0, 30.0, 50.0],
        "body_part": ["Right Foot", "Right Foot", "Left Foot", "Head"], "gender": "male",
        "technique": "Normal", "shot_type": "Open Play", "play_pattern": "Regular Play",
        "assist_type": None, "assist_style": None, "assist_height": None,
        "first_time": False, "under_pressure": False, "prev_shot_same_possession": False,
        "secs_since_prev_shot": np.nan, "team_score_before": 0, "opp_score_before": 0,
    })
    f = build_features(shots, pd.DataFrame(columns=["shot_id", "x", "y", "teammate", "is_keeper"]))
    assert f["inverted_foot"].tolist() == [True, False, False, False]
    assert f["body_part"].tolist() == ["Foot", "Foot", "Foot", "Head"]
    assert f["assist_type"].tolist() == ["none"] * 4
    assert f["secs_since_prev_shot_capped"].tolist() == [30.0] * 4


@requires_built
def test_built_feature_table():
    if not config.FEATURES_DEV.exists():
        pytest.skip("features not built; run `python -m openxg features`")
    f = pd.read_parquet(config.FEATURES_DEV)
    shots = pd.read_parquet(config.SHOTS_DEV, columns=["shot_id", "is_penalty"])
    assert len(f) == 96737
    assert f["shot_id"].tolist() == shots["shot_id"].tolist()
    assert f["shot_id"].is_unique
    np_rows = ~shots["is_penalty"].to_numpy()
    for s in MAIN_SETS:
        assert not f.loc[np_rows, FEATURE_SETS[s]].isna().any().any(), s

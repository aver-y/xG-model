"""TR robustness: position perturbations and the shot-detection simulation (preregistration §7)."""

import numpy as np
import pandas as pd
import pytest

from openxg import robustness


def _ff():
    return pd.DataFrame({"shot_id": ["a"] * 4 + ["b"] * 3, "x": np.arange(7.0) + 100, "y": np.full(7, 40.0),
                         "teammate": [False, False, True, False, False, True, False],
                         "is_keeper": [True, False, False, False, True, False, False]})


def test_drop_players_keeps_the_opposing_keeper():
    ff = _ff()
    out = robustness.drop_players(ff, 1.0, np.random.default_rng(0))
    assert len(out) == 2 and out["is_keeper"].all()
    assert len(robustness.drop_players(ff, 0.0, np.random.default_rng(0))) == len(ff)


def test_drop_keeper_removes_only_keepers():
    ff = _ff()
    out = robustness.drop_keeper(ff, np.array(["a", "b"]), 1.0, np.random.default_rng(0))
    assert not out["is_keeper"].any() and len(out) == len(ff) - 2


def test_noise_has_the_requested_scale():
    rng = np.random.default_rng(0)
    shots = pd.DataFrame({"x": np.full(20000, 100.0), "y": np.full(20000, 40.0)})
    ff = pd.DataFrame({"x": np.full(20000, 110.0), "y": np.full(20000, 40.0)})
    s, f = robustness.add_noise(shots, ff, 2.0, rng)
    assert f["x"].std() == pytest.approx(2.0, rel=0.03)
    assert s["y"].std() == pytest.approx(2.0, rel=0.03)
    assert (s["x"] <= 119.95).all()


def test_detection_error_perfect_detection_is_unbiased():
    rng = np.random.default_rng(1)
    p = rng.uniform(0.01, 0.5, 3000)
    tm = np.repeat(np.arange(300), 10)
    out = robustness.detection_error(p, tm, reps=20).set_index(["recall", "miss_pattern", "precision"])
    perfect = out.loc[(1.0, "random", 1.0)]
    assert perfect["bias_per_team_match"] == 0 and perfect["rmse_per_team_match"] == 0
    # Random misses at recall r lose a share 1 - r of the total on average.
    assert out.loc[(0.9, "random", 1.0), "relative_bias"] == pytest.approx(-0.1, abs=0.01)
    # Missing mostly low-xG shots loses less xG than missing at random.
    assert out.loc[(0.8, "low_xg", 1.0), "relative_bias"] > out.loc[(0.8, "random", 1.0), "relative_bias"]
    # False positives add xG.
    assert out.loc[(1.0, "random", 0.9), "bias_per_team_match"] > 0


"""Metrics, bootstrap, meta-analysis and folds (preregistration §4.4, §5)."""

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import brier_score_loss, log_loss as sk_log_loss, roc_auc_score

from openxg import config, evaluation as ev
from openxg.matches import final_test_ids

from conftest import requires_built


def _data(n=20000, seed=0):
    rng = np.random.default_rng(seed)
    p = rng.uniform(0.01, 0.6, n)
    return rng.random(n) < p, p


def test_point_metrics_match_sklearn():
    y, p = _data()
    assert ev.brier(y, p) == pytest.approx(brier_score_loss(y, p))
    assert ev.log_loss(y, p) == pytest.approx(sk_log_loss(y, p))
    p_tied = np.round(p, 2)  # many ties
    assert ev.auc(y, p_tied) == pytest.approx(roc_auc_score(y, p_tied))
    w = np.random.default_rng(1).integers(0, 4, len(y)).astype(float)
    assert ev.auc(y, p_tied, w) == pytest.approx(roc_auc_score(y, p_tied, sample_weight=w))


def test_degenerate_cases():
    y = np.array([0, 1, 1, 0, 1], dtype=float)
    assert ev.brier(y, y) == 0
    assert ev.auc(y, np.full(5, 0.3)) == 0.5
    assert np.isnan(ev.auc(np.zeros(5), np.linspace(0.1, 0.5, 5)))


def test_goals_ratio_is_one_when_p_is_each_groups_rate():
    rng = np.random.default_rng(2)
    g = rng.integers(0, 5, 5000)
    y = rng.random(5000) < (0.05 + 0.04 * g)
    rate = pd.Series(y).groupby(g).transform("mean").to_numpy()
    assert ev.goals_ratio(y, rate) == pytest.approx(1.0)
    for k in range(5):
        assert ev.goals_ratio(y[g == k], rate[g == k]) == pytest.approx(1.0)


def test_calibration_intercept_and_slope_recover_truth():
    rng = np.random.default_rng(3)
    eta = rng.normal(-2.2, 1.0, 200000)
    p = 1 / (1 + np.exp(-eta))
    y = rng.random(len(p)) < p
    assert ev.calibration_intercept(y, p) == pytest.approx(0, abs=0.03)
    a, b = ev.calibration_slope(y, p)
    assert (a, b) == pytest.approx((0, 1), abs=0.04)
    # Halving the logits makes predictions too timid: the slope needed is ~2.
    _, b2 = ev.calibration_slope(y, 1 / (1 + np.exp(-eta / 2)))
    assert b2 == pytest.approx(2, abs=0.08)
    # A pure intercept shift moves alpha by the shift and leaves the slope at 1.
    shifted = 1 / (1 + np.exp(-(eta + 0.5)))
    assert ev.calibration_intercept(y, shifted) == pytest.approx(-0.5, abs=0.03)
    assert ev.calibration_slope(y, shifted)[1] == pytest.approx(1, abs=0.04)


def test_random_effects_worked_example():
    """theta = .1, .3, .5 with SE .1 each: Q = 8, tau^2 = (8 - 2) / 200 = 0.03, I^2 = 0.75."""
    r = ev.random_effects([0.1, 0.3, 0.5], [0.1, 0.1, 0.1])
    assert r["Q"] == pytest.approx(8)
    assert r["tau2"] == pytest.approx(0.03)
    assert r["mean"] == pytest.approx(0.3)
    assert r["se"] == pytest.approx(np.sqrt(1 / 75))
    half = 12.7062047 * np.sqrt(0.03 + 1 / 75)  # t(1, 0.975)
    assert (r["pi_lo"], r["pi_hi"]) == pytest.approx((0.3 - half, 0.3 + half))
    assert r["I2"] == pytest.approx(0.75)
    homog = ev.random_effects([0.3, 0.3, 0.3, 0.3], [0.1, 0.2, 0.1, 0.3])
    assert homog["tau2"] == 0 and homog["mean"] == pytest.approx(0.3)


def _clustered(n_matches=200, per=20, seed=4):
    rng = np.random.default_rng(seed)
    match = np.repeat(np.arange(n_matches), per)
    level = rng.uniform(0.0, 0.5, n_matches)[match]  # shots in a match share their scoring level
    y = rng.random(len(match)) < level
    return match, y.astype(float), np.full(len(match), 0.25)


def test_bootstrap_resamples_matches_not_shots():
    match, y, p = _clustered()
    strata = np.zeros(len(match))
    by_match = ev.MatchBootstrap(match, strata, n_boot=400, seed=1)
    by_shot = ev.MatchBootstrap(np.arange(len(match)), strata, n_boot=400, seed=1)
    err = ev.squared_error(y, p)
    w_match = np.subtract(*ev.percentile_ci(by_match.mean(err))[::-1])
    w_shot = np.subtract(*ev.percentile_ci(by_shot.mean(err))[::-1])
    assert w_match > 1.5 * w_shot
    # Each replicate draws exactly as many matches as there are, within each stratum.
    assert (by_match.counts.sum(axis=1) == 200).all()


def test_bootstrap_is_seeded():
    match, y, p = _clustered()
    a = ev.MatchBootstrap(match, np.zeros(len(match)), n_boot=50, seed=7)
    b = ev.MatchBootstrap(match, np.zeros(len(match)), n_boot=50, seed=7)
    assert np.array_equal(a.counts, b.counts)


def test_stratified_bootstrap_keeps_strata_sizes():
    match = np.repeat(np.arange(30), 5)
    strata = np.repeat([0, 1, 2], 50)
    boot = ev.MatchBootstrap(match, strata, n_boot=100)
    for s, cols in ((0, slice(0, 10)), (1, slice(10, 20)), (2, slice(20, 30))):
        assert (boot.counts[:, cols].sum(axis=1) == 10).all()


def test_paired_difference_refuses_different_shots():
    match, y, p = _clustered()
    boot = ev.MatchBootstrap(match, np.zeros(len(match)), n_boot=50)
    ids = np.arange(len(y)).astype(str)
    with pytest.raises(ValueError):
        ev.paired_difference(boot, y, p, p, ids, ids[::-1])
    same = ev.paired_difference(boot, y, p, p, ids, ids)
    assert same["d_brier"] == 0 and same["d_brier_lo"] == 0


def test_reliability_and_ece():
    y, p = _data()
    t = ev.reliability_table(y, p)
    assert t["n"].sum() == len(y)
    assert ((t["lo"] <= t["observed"]) & (t["observed"] <= t["hi"])).all()
    assert ev.ece(y, p) < 0.02
    q = ev.reliability_table(y, p, quantile=True)
    assert q["n"].min() > 0.08 * len(y)


@requires_built
def test_loco_folds_on_dev():
    shots = pd.read_parquet(config.SHOTS_DEV)
    shots = shots[ev.modelled(shots)].reset_index(drop=True)
    folds = ev.loco_folds(shots)
    assert len(folds) == 17 and folds[-1][0] == "small"
    seen = np.concatenate([te for _, _, te in folds])
    assert len(seen) == len(shots) == len(np.unique(seen))
    comp = shots["competition_id"].to_numpy()
    for _, tr, te in folds:
        assert not set(comp[tr]) & set(comp[te])
    small = folds[-1][2]
    assert set(comp[small]) == {35, 44, 81, 87, 116, 1470}
    assert not set(shots["match_id"]) & final_test_ids()


def test_fast_auc_bootstrap_matches_generic():
    match, y, _ = _clustered()
    p = np.round(np.random.default_rng(5).uniform(0, 0.5, len(y)), 2)
    boot = ev.MatchBootstrap(match, np.zeros(len(match)), n_boot=30, seed=2)
    mask = np.arange(len(y)) % 3 != 0
    assert np.allclose(ev.boot_auc(boot, y, p, mask), ev.boot_metric(boot, ev.auc, y, p, mask))

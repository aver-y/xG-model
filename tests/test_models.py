"""Models, calibration and the nested LOCO engine (preregistration §4)."""

import numpy as np
import pandas as pd
import pytest

from openxg import config, train
from openxg.calibration import Calibrator
from openxg.evaluation import fold_labels
from openxg.features import FEATURE_SETS, MONOTONE
from openxg.models import LGBMModel, Schema, load_model, make_model, sample_configs, save_model

from conftest import requires_built


def synthetic(n_comp=6, per=300, seed=0):
    """Shots from ``n_comp`` competitions with a known logistic truth in distance and angle."""
    rng = np.random.default_rng(seed)
    n = n_comp * per
    d = rng.uniform(2, 40, n)
    a = np.clip(rng.normal(0.5, 0.2, n), 0.01, 3)
    bp = rng.choice(["Foot", "Head", "Other"], n, p=[0.75, 0.2, 0.05])
    eta = -0.5 - 0.12 * d + 1.5 * a - 0.8 * (bp == "Head")
    shots = pd.DataFrame({
        "shot_id": [f"s{i}" for i in range(n)], "match_id": np.arange(n) // 25,
        "competition_id": np.repeat(np.arange(n_comp) * 10 + 1, per),
        "is_goal": rng.random(n) < 1 / (1 + np.exp(-eta)),
    })
    feats = pd.DataFrame({"shot_id": shots["shot_id"], "distance": d, "angle": a,
                          "is_female": rng.random(n) < 0.3, "body_part": bp})
    return shots, feats


def study(kind, shots, feats, cols=("distance", "angle", "is_female", "body_part"), **kw):
    pens = pd.DataFrame({"competition_id": shots["competition_id"].unique().repeat(4),
                         "is_goal": [True, True, True, False] * shots["competition_id"].nunique()})
    folds = fold_labels(shots, small_max=0)
    return train.Study(kind, "S", list(cols), shots, feats, folds, pens, n_configs=2, inner_splits=3, **kw)


class Recorder:
    """Fake model: records the row ids it is fitted on; predicts 0.1 + id * 1e-6 (ids decode)."""

    log: list = []

    def __init__(self, *a, **k):
        pass

    def fit(self, X, y):
        Recorder.log.append(("fit", X[:, 0].astype(int)))
        return self

    def predict_proba(self, X):
        Recorder.log.append(("predict", X[:, 0].astype(int)))
        return 0.1 + X[:, 0] * 1e-6


def test_out_of_competition_guarantee(monkeypatch, tmp_path):
    shots, feats = synthetic()
    feats = feats.assign(distance=np.arange(len(feats), dtype=float))  # column 0 = row id
    comp = shots["competition_id"].to_numpy()
    Recorder.log = []
    seen_by_calibrator = []
    real_fit_all = train.fit_all
    monkeypatch.setattr(train, "make_model", lambda *a, **k: Recorder())
    monkeypatch.setattr(train, "fit_all", lambda oof, y: (seen_by_calibrator.append(oof.copy()), real_fit_all(oof, y))[1])
    monkeypatch.setattr(config, "LOCO_MODELS", tmp_path / "loco")
    monkeypatch.setattr(config, "WEIGHTS", tmp_path / "w")
    monkeypatch.setattr(train, "save_model", lambda *a, **k: [])
    preds, _ = train.run_study(study("logreg", shots, feats), n_jobs=1, verbose=False)

    # Every fitted model predicts only competitions it never trained on.
    log = Recorder.log
    pairs = 0
    for i, (kind, fit_ids) in enumerate(log):
        if kind == "fit" and i + 1 < len(log) and log[i + 1][0] == "predict":
            assert not set(comp[fit_ids]) & set(comp[log[i + 1][1]])
            pairs += 1
    released = [ids for k, ids in log if k == "fit" and len(ids) == len(shots)]
    assert len(released) == 1  # the release model alone trains on every competition, predicts nothing
    assert len(log) == 2 * pairs + 1  # every other fit is followed by its own prediction
    # Calibrators only see predictions of training-competition shots.
    names = sorted(set(fold_labels(shots, 0)), key=int) + ["all"]
    for name, oof in zip(names, seen_by_calibrator):
        ids = np.rint((oof - 0.1) * 1e6).astype(int)
        if name != "all":
            assert str(int(name)) not in set(comp[ids].astype(str))
    # Each prediction row is out of competition and appears once per calibration.
    raw = preds[preds["calibration"] == "none"]
    assert raw["shot_id"].is_unique and len(raw) == len(shots)
    assert (raw["fold"].astype(int) == raw["competition_id"]).all()


def test_penalty_rate_uses_training_competitions_only(tmp_path, monkeypatch):
    shots, feats = synthetic(n_comp=6)
    monkeypatch.setattr(config, "LOCO_MODELS", tmp_path / "loco")
    monkeypatch.setattr(config, "WEIGHTS", tmp_path / "w")
    s = study("logreg", shots, feats)
    held = s.penalties["competition_id"].iloc[0]
    s.penalties.loc[s.penalties["competition_id"] == held, "is_goal"] = False  # held-out comp: 0/4
    train.run_study(s, n_jobs=1, verbose=False)
    _, _, meta = load_model(tmp_path / "loco" / "logreg_S" / str(held))
    assert meta["penalty_rate"] == pytest.approx(0.75)


def test_equal_budget_and_determinism(tmp_path, monkeypatch):
    shots, feats = synthetic()
    monkeypatch.setattr(config, "LOCO_MODELS", tmp_path / "loco")
    monkeypatch.setattr(config, "WEIGHTS", tmp_path / "w")
    p1, l1 = train.run_study(study("lgbm", shots, feats), n_jobs=2, verbose=False)
    p2, _ = train.run_study(study("lgbm", shots, feats), n_jobs=2, verbose=False)
    _, l3 = train.run_study(study("logreg", shots, feats), n_jobs=2, verbose=False)
    assert p1.equals(p2)
    assert l1.groupby("fold").size().equals(l3.groupby("fold").size())
    assert (p1["p"] > 0).all() and (p1["p"] < 1).all() and not p1["p"].isna().any()


def test_unseen_categories_do_not_crash():
    shots, feats = synthetic()
    sch = Schema.from_frame(feats.assign(body_part=feats["body_part"].where(feats.index > 10, "Weird")),
                            ["distance", "angle", "is_female", "body_part"])
    X = sch.encode(feats)
    train_rows = feats["body_part"].to_numpy() != "Head"  # "Head" never seen in training
    for kind, params in (("logreg", {"C": 1.0}), ("lgbm", sample_configs("lgbm", 1)[0])):
        m = make_model(kind, sch, params).fit(X[train_rows], shots["is_goal"].to_numpy()[train_rows])
        p = m.predict_proba(X[~train_rows])
        assert np.isfinite(p).all() and ((p > 0) & (p < 1)).all()
    unknown = sch.encode(feats.assign(body_part="NeverSeen"))
    assert np.isnan(unknown[:, 3]).all()


def test_save_load_round_trip(tmp_path):
    shots, feats = synthetic()
    sch = Schema.from_frame(feats, ["distance", "angle", "is_female", "body_part"])
    X, y = sch.encode(feats), shots["is_goal"].to_numpy()
    for kind, params in (("logreg", {"C": 0.5}), ("lgbm", sample_configs("lgbm", 1)[0])):
        m = make_model(kind, sch, params).fit(X, y)
        cals = {"platt": Calibrator("platt").fit(m.predict_proba(X), y)}
        save_model(m, cals, tmp_path / kind, {"penalty_rate": 0.77})
        m2, cals2, meta = load_model(tmp_path / kind)
        assert np.array_equal(m.predict_proba(X[:100]), m2.predict_proba(X[:100]))
        assert np.array_equal(cals["platt"].transform(m.predict_proba(X[:100])),
                              cals2["platt"].transform(m2.predict_proba(X[:100])))
        assert meta["penalty_rate"] == 0.77


def test_calibrators():
    rng = np.random.default_rng(1)
    p = rng.uniform(0.01, 0.6, 20000)
    y = rng.random(20000) < np.clip(1.5 * p, 0, 1)  # model underpredicts by half
    for method in ("platt", "isotonic"):
        q = Calibrator(method).fit(p, y).transform(p)
        assert abs(q.mean() - y.mean()) < 0.01
        assert ((q > 0) & (q < 1)).all()
    assert np.array_equal(Calibrator("none").fit(p, y).transform(p), np.clip(p, 1e-6, 1 - 1e-6))


@requires_built
def test_monotone_constraint_on_dev_grid():
    """Raising distance (or lowering angle) never raises xG, on 1,000 dev rows (preregistration §4.3)."""
    if not config.FEATURES_DEV.exists():
        pytest.skip("features not built")
    shots, feats, _, _ = train.load_dev()
    sch = Schema.from_frame(feats, FEATURE_SETS["T2"])
    X, y = sch.encode(feats), shots["is_goal"].to_numpy()
    rows = np.random.default_rng(0).choice(len(y), 20000, replace=False)
    m = LGBMModel(sch, sample_configs("lgbm", 1)[0]).fit(X[rows], y[rows])
    probe = X[rows[:1000]]
    for feat, sign, grid in (("distance", -1, np.linspace(1, 60, 25)), ("angle", 1, np.linspace(0.02, 2.5, 25))):
        j = sch.features.index(feat)
        assert MONOTONE[feat] == sign
        preds = []
        for v in grid:
            Z = probe.copy()
            Z[:, j] = v
            preds.append(m.predict_proba(Z))
        steps = np.diff(np.column_stack(preds), axis=1) * sign
        assert (steps >= -1e-12).all(), feat

"""Freeze manifest and the guarded, run-once final test (preregistration §10)."""

import json

import numpy as np
import pandas as pd
import pytest

from openxg import config, final

from conftest import requires_built


@pytest.fixture
def sandbox(tmp_path, monkeypatch):
    """Weights, freeze manifest and final reports in a temporary folder; git calls faked."""
    w = tmp_path / "weights"
    w.mkdir()
    (w / "logreg_T0.json").write_text("{}")
    monkeypatch.setattr(config, "WEIGHTS", w)
    monkeypatch.setattr(config, "FROZEN", w / "FROZEN.json")
    monkeypatch.setattr(config, "FINAL_REPORTS", tmp_path / "final")
    monkeypatch.setattr(final, "git_head", lambda: "abc123")
    monkeypatch.setattr(final, "git_dirty", lambda: "")
    return w


def test_final_test_refuses_without_confirm(sandbox):
    final.freeze()
    with pytest.raises(SystemExit, match="--confirm"):
        final.check_ready(confirm=False, rerun_reason=None)


def test_final_test_refuses_without_manifest(sandbox):
    with pytest.raises(SystemExit, match="freeze"):
        final.check_ready(confirm=True, rerun_reason=None)


def test_final_test_refuses_changed_weights(sandbox):
    final.freeze()
    (sandbox / "logreg_T0.json").write_text('{"changed": true}')
    with pytest.raises(SystemExit, match="differ"):
        final.check_ready(confirm=True, rerun_reason=None)


def test_final_test_refuses_dirty_tree(sandbox, monkeypatch):
    final.freeze()
    monkeypatch.setattr(final, "git_dirty", lambda: " M src/openxg/models.py")
    with pytest.raises(SystemExit, match="dirty"):
        final.check_ready(confirm=True, rerun_reason=None)


def test_final_test_runs_once(sandbox):
    final.freeze()
    assert final.check_ready(confirm=True, rerun_reason=None)["git_commit_of_code"] == "abc123"
    config.FINAL_REPORTS.mkdir()
    (config.FINAL_REPORTS / "RUN.json").write_text("{}")
    with pytest.raises(SystemExit, match="already ran"):
        final.check_ready(confirm=True, rerun_reason=None)
    assert final.check_ready(confirm=True, rerun_reason="metric bug fixed, see PR #12")


@requires_built
def test_final_test_end_to_end_on_a_fake_locked_folder(tmp_path, monkeypatch, fixture_tables):
    """The whole final-test path on dev fixture shots disguised as a locked folder.

    Uses the real released weights (skips if they don't exist yet) but never the real locked data.
    """
    if not (config.WEIGHTS / "defaults.json").exists() or not (config.WEIGHTS / "lgbm_T3.json").exists():
        pytest.skip("released weights not built yet")
    from openxg.features import build_features
    from openxg.shots import statsbomb_xg_from_events

    shots, ff = fixture_tables
    locked = tmp_path / "locked"
    locked.mkdir()
    shots.to_parquet(locked / "shots.parquet", index=False)
    build_features(shots, ff).to_parquet(locked / "features.parquet", index=False)
    sb = pd.DataFrame({"shot_id": shots["shot_id"], "statsbomb_xg": np.clip(np.random.default_rng(0).uniform(0, 0.4, len(shots)), 0.01, 1)})
    sb.to_parquet(locked / "sbxg.parquet", index=False)
    t3 = pd.read_parquet(config.FEATURES360_DEV)
    t3[t3["shot_id"].isin(set(shots["shot_id"]))].to_parquet(locked / "t3.parquet", index=False)
    for name, file in (("SHOTS_TEST", "shots.parquet"), ("FEATURES_TEST", "features.parquet"),
                       ("SBXG_TEST", "sbxg.parquet"), ("FEATURES360_TEST", "t3.parquet")):
        monkeypatch.setattr(config, name, locked / file)
    monkeypatch.setattr(config, "FINAL_REPORTS", tmp_path / "final")
    monkeypatch.setattr(config, "FROZEN", tmp_path / "FROZEN.json")
    monkeypatch.setattr(final, "git_head", lambda: "abc123")
    monkeypatch.setattr(final, "git_dirty", lambda: "")
    # Pretend the fixture's Euro 2020 (55/43) is a 360 test competition so that branch runs too.
    monkeypatch.setattr(final, "TEST_360", {(55, 43), (9, 281)})
    final.freeze()
    final.run(confirm=True)
    out = tmp_path / "final"
    pooled = pd.read_csv(out / "metrics_pooled.csv")
    assert {"lgbm", "logreg", "statsbomb", "constant"} <= set(pooled["model"])
    assert (out / "study360" / "paired_T3_minus_T2.csv").exists()
    assert json.loads((out / "RUN.json").read_text())["n_test_shots"] == int((~shots["is_penalty"]).sum())
    with pytest.raises(SystemExit, match="already ran"):
        final.run(confirm=True)

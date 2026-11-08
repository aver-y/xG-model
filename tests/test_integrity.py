"""Split isolation, label integrity and determinism of the built tables."""

import hashlib

import pandas as pd

from openxg import build, config, matches
from openxg.shots import SHOT_COLUMNS

from conftest import requires_built, requires_raw

KNOWN_MISMATCHES = config.REPO_ROOT / "tests" / "known_label_mismatches.csv"


@requires_raw
def test_split_file_matches_definition(match_table):
    committed = pd.read_csv(config.FINAL_TEST_CSV)
    rebuilt = matches.final_test_split(match_table)
    assert committed["match_id"].tolist() == rebuilt["match_id"].tolist()
    assert set(zip(committed["competition_id"], committed["season_id"])) == set(matches.FINAL_TEST_SEASONS)


@requires_built
def test_dev_and_test_shots_are_disjoint():
    test_ids = matches.final_test_ids()
    dev = pd.read_parquet(config.SHOTS_DEV, columns=["match_id", "shot_id"])
    assert not set(dev["match_id"]) & test_ids
    locked = pd.read_parquet(config.SHOTS_TEST, columns=["match_id", "shot_id"])
    assert set(locked["match_id"]) <= test_ids
    assert not set(dev["shot_id"]) & set(locked["shot_id"])


@requires_built
def test_dev_table_shape():
    dev = pd.read_parquet(config.SHOTS_DEV)
    assert list(dev.columns) == SHOT_COLUMNS
    assert dev["shot_id"].is_unique
    assert (dev["period"] < 5).all()
    ff = pd.read_parquet(config.FREEZE_DEV, columns=["shot_id"])
    assert set(ff["shot_id"]) <= set(dev["shot_id"])
    sb = pd.read_parquet(config.SBXG_DEV)
    assert sb["shot_id"].tolist() == dev["shot_id"].tolist()


@requires_built
def test_label_mismatches_are_all_known():
    """Every match whose event goals disagree with matches.json must be listed and explained."""
    found = pd.read_csv(config.REPORTS / "label_mismatches.csv")
    known = pd.read_csv(KNOWN_MISMATCHES)
    unexplained = set(found["match_id"]) - set(known["match_id"])
    assert not unexplained, f"investigate and add to {KNOWN_MISMATCHES.name}: {sorted(unexplained)}"


def _hashes(folder):
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(folder.iterdir())}


def test_build_is_deterministic(fixture_matches, tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    for out in (a, b):
        out.mkdir()
        for _, meta, _ in fixture_matches.values():
            build.process_match({k: meta[k] for k in build.META_KEYS}, out)
    assert _hashes(a) == _hashes(b)

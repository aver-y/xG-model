"""Shots and freeze frames share one coordinate frame, attacking towards x = 120."""

import pytest

from openxg.shots import freeze_frames_from_events, shots_from_events


def _raw_shots(raw):
    return {e["id"]: e for e in raw if e["type"]["name"] == "Shot" and e["period"] < 5}


def _expected_shift(raw) -> float:
    """Kloppy moves cell coordinates to cell centres: half a yard when every shot in the
    file is on whole yards (older data), half a tenth otherwise."""
    integer = all(float(v).is_integer() for e in raw if e["type"]["name"] == "Shot" for v in e["location"])
    return 0.5 if integer else 0.05


def test_both_coordinate_fidelities_are_covered(fixture_matches):
    assert {_expected_shift(raw) for _, _, raw in fixture_matches.values()} == {0.5, 0.05}


def test_shot_shift_is_half_a_cell(fixture_matches):
    for mid, (events, meta, raw) in fixture_matches.items():
        shift = _expected_shift(raw)
        by_id = _raw_shots(raw)
        for s in shots_from_events(events, meta).itertuples():
            loc = by_id[s.shot_id]["location"]
            assert (loc[0] - s.x, loc[1] - s.y) == pytest.approx((shift, shift)), f"match {mid}"


def test_freeze_frames_move_with_their_shot(fixture_matches):
    for mid, (events, meta, raw) in fixture_matches.items():
        shots = shots_from_events(events, meta).set_index("shot_id")
        ff = freeze_frames_from_events(events)
        by_id = _raw_shots(raw)
        shift = _expected_shift(raw)
        for shot_id, players in ff.groupby("shot_id", sort=False):
            raw_ff = by_id[shot_id]["shot"]["freeze_frame"]
            assert len(players) == len(raw_ff) == shots.loc[shot_id, "n_freeze_frame"]
            for p, r in zip(players.itertuples(), raw_ff):
                assert (r["location"][0] - p.x, r["location"][1] - p.y) == pytest.approx((shift, shift)), f"match {mid}"


def test_attacking_towards_x_120(fixture_matches):
    for events, meta, _ in fixture_matches.values():
        shots = shots_from_events(events, meta)
        assert (shots.x > 60).mean() > 0.95
        ff = freeze_frames_from_events(events)
        keepers = ff[ff.is_keeper & ~ff.teammate]
        assert keepers.x.median() > 110

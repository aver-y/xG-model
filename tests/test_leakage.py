"""No information from after the shot may reach the shot table."""

import math

from kloppy.domain import EventType, ShotResult

from openxg.shots import FORBIDDEN_COLUMNS, FREEZE_COLUMNS, SHOT_COLUMNS, freeze_frames_from_events, shots_from_events


def test_allowlist_has_no_forbidden_columns():
    assert not FORBIDDEN_COLUMNS & set(SHOT_COLUMNS)
    assert not FORBIDDEN_COLUMNS & set(FREEZE_COLUMNS)


def test_built_columns_are_exactly_the_allowlist(fixture_matches):
    for events, meta, _ in fixture_matches.values():
        assert list(shots_from_events(events, meta).columns) == SHOT_COLUMNS
        assert list(freeze_frames_from_events(events).columns) == FREEZE_COLUMNS


def _same(a, b) -> bool:
    if a is None or (isinstance(a, float) and math.isnan(a)):
        return b is None or (isinstance(b, float) and math.isnan(b))
    return a == b


def test_truncation(fixture_matches):
    """Rebuilding each shot from only the events up to it gives an identical row.

    Catches score-state, rebound and assist leaks: any column that peeks at later
    events changes when those events are removed.
    """
    for mid, (events, meta, _) in fixture_matches.items():
        full = shots_from_events(events, meta).set_index("shot_id")
        positions = {
            e.event_id: i for i, e in enumerate(events)
            if e.event_type == EventType.SHOT and e.result != ShotResult.OWN_GOAL
        }
        for shot_id, row in full.iterrows():
            truncated = shots_from_events(events[: positions[shot_id] + 1], meta).set_index("shot_id")
            assert truncated.index[-1] == shot_id
            short = truncated.loc[shot_id]
            diffs = [c for c in full.columns if c != "is_goal" and not _same(row[c], short[c])]
            assert not diffs, f"match {mid} shot {shot_id}: {diffs} change when later events are removed"


def test_shot_rows_ignore_later_events(fixture_matches):
    """Changing every event after a shot (here: dropping them) never changes earlier rows."""
    for events, meta, _ in fixture_matches.values():
        full = shots_from_events(events, meta)
        half = shots_from_events(events[: len(events) // 2], meta)
        assert full.head(len(half)).equals(half)

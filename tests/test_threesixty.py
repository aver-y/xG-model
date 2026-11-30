"""360 frames: coordinate frame, split isolation and T3 features (docs/features.md, T3)."""

import io
import json

import numpy as np
import pandas as pd
import pytest

from openxg import config, threesixty
from openxg.features import T3_EXTRA
from openxg.matches import final_test_ids

requires_360 = pytest.mark.skipif(not config.FRAMES360_DEV.exists(),
                                  reason="360 tables not built; run `python -m openxg threesixty`")
FIXTURES_360 = (3794686, 3895052)


@requires_360
def test_coordinates_match_kloppy():
    """Our 360 locations equal kloppy's own conversion (parse_coordinates at the match's fidelity).

    kloppy's full 360 loader crashes on these files (a None player in its keeper fix-up), so
    the test applies the same helper kloppy uses, at the fidelity kloppy would detect.
    """
    from kloppy.infra.serializers.event.statsbomb.deserializer import StatsBombDeserializer, StatsBombInputs
    from kloppy.infra.serializers.event.statsbomb.helpers import parse_coordinates

    frames = pd.read_parquet(config.FRAMES360_DEV)
    for mid in FIXTURES_360:
        ev_bytes = (config.RAW / "events" / f"{mid}.json").read_bytes()
        inputs = StatsBombInputs(event_data=io.BytesIO(ev_bytes), lineup_data=io.BytesIO(b"[]"),
                                 three_sixty_data=None)
        _, _, _, version = StatsBombDeserializer(event_types=None, coordinate_system="statsbomb").load_data(inputs)
        raw = {e["event_uuid"]: e for e in json.loads((config.RAW_360 / f"{mid}.json").read_text(encoding="utf-8"))}
        ours = frames[frames["event_uuid"].isin(raw)]
        assert len(ours) > 100
        for uuid, rows in ours.groupby("event_uuid", sort=False):
            expected = [parse_coordinates(p["location"], version.xy_fidelity_version) for p in raw[uuid]["freeze_frame"]]
            assert np.allclose(rows["x"], [p.x for p in expected], atol=1e-9)
            assert np.allclose(rows["y"], [p.y for p in expected], atol=1e-9)


@requires_360
def test_dev_360_tables_hold_no_final_test_match():
    shots = pd.read_parquet(config.SHOTS_DEV, columns=["shot_id", "match_id"]).set_index("shot_id")["match_id"]
    test_ids = final_test_ids()
    for path in (config.FRAMES360_DEV, config.VISIBLE360_DEV, config.FEATURES360_DEV):
        t = pd.read_parquet(path, columns=["shot_id"])
        assert t["shot_id"].isin(shots.index).all(), path.name
        assert not set(shots.loc[t["shot_id"].unique()]) & test_ids, path.name


@requires_360
def test_360_shot_frames_attack_towards_x_120():
    f = pd.read_parquet(config.FRAMES360_DEV)
    f = f[f["kind"] == "shot"]
    assert f.loc[f["keeper"] & ~f["teammate"], "x"].median() > 110
    feats = pd.read_parquet(config.FEATURES360_DEV)
    assert list(feats.columns) == ["shot_id", *T3_EXTRA]
    assert not feats[T3_EXTRA].isna().any().any()


def _toy(polygon, kp_polygon=None, kp_players=()):
    shots = pd.DataFrame({"shot_id": ["s"], "x": [108.0], "y": [40.0]})
    frames = [("s", "s", "shot", 114.0, 40.0, False, False, False),   # defender in the triangle
              ("s", "s", "shot", 119.0, 40.0, False, False, True),    # keeper
              ("s", "s", "shot", 108.0, 40.0, True, True, False),     # the shooter (actor)
              ("s", "s", "shot", 110.0, 30.0, True, False, False)]    # a teammate
    frames += [("k", "s", "key_pass", *p) for p in kp_players]
    frames = pd.DataFrame(frames, columns=threesixty.FRAME_COLUMNS)
    visible = [("s", "s", "shot", polygon)]
    if kp_polygon is not None:
        visible.append(("k", "s", "key_pass", kp_polygon))
    return shots, frames, pd.DataFrame(visible, columns=threesixty.VISIBLE_COLUMNS)


WHOLE = [0, 0, 120, 0, 120, 80, 0, 80]
LEFT_HALF = [0, 0, 60, 0, 60, 80, 0, 80]


def test_t3_features_on_hand_made_frames():
    kp = [(95.0, 40.0, True, True, False),     # passer at x = 95
          (100.0, 40.0, False, False, False),  # goal-side of the ball, outside the box
          (105.0, 40.0, False, False, False),  # goal-side and in the box
          (90.0, 40.0, False, False, False),   # behind the ball
          (119.0, 40.0, False, False, True)]   # keeper: never counted
    r = threesixty.t3_features(*_toy(WHOLE, WHOLE, kp)).iloc[0]
    assert r.tri_visible_frac == 1 and r.box_visible_frac == 1
    assert (r.n_opp_in_tri_vis, r.n_opp_visible, r.n_team_visible) == (1, 2, 1)
    assert r.kp_frame_present
    assert (r.kp_n_opp_goal_side, r.kp_n_opp_in_box, r.kp_box_visible_frac) == (2, 1, 1)

    hidden = threesixty.t3_features(*_toy(LEFT_HALF)).iloc[0]
    assert hidden.tri_visible_frac == 0 and hidden.box_visible_frac == 0
    assert not hidden.kp_frame_present and hidden.kp_n_opp_goal_side == 0


def test_triangle_grid_spans_the_triangle():
    u, v = np.array([0.0, 1.0, 0.0]), np.array([0.0, 0.0, 1.0])
    pts = threesixty.triangle_grid(108.0, 40.0, u, v)
    assert np.allclose(pts, [[108, 40], [120, 36], [120, 44]])


def test_mask_to_visible_drops_players_outside_the_camera_view():
    ff = pd.DataFrame({"shot_id": ["s", "s"], "x": [30.0, 110.0], "y": [40.0, 40.0],
                       "teammate": [False, False], "is_keeper": [False, False]})
    visible = pd.DataFrame([("s", "s", "shot", [60, 0, 120, 0, 120, 80, 60, 80])], columns=threesixty.VISIBLE_COLUMNS)
    out = threesixty.mask_to_visible(ff, visible)
    assert out["x"].tolist() == [110.0]

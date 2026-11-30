"""Hand-computed geometry cases (docs/features.md)."""

import math

import numpy as np
import pandas as pd
import pytest

from openxg import geometry as geo
from openxg.features import position_level


def test_distance_and_angle():
    assert geo.distance(108, 40) == pytest.approx(12)
    assert geo.angle(108, 40) == pytest.approx(0.6435, abs=1e-4)
    assert geo.distance(114, 30) == pytest.approx(11.662, abs=1e-3)
    assert geo.angle(114, 30) == pytest.approx(0.3805, abs=1e-4)


def test_x_is_clipped_before_geometry():
    assert geo.distance(120.45, 40) == pytest.approx(0.05)
    assert np.isfinite(geo.angle(120.45, 30))


def test_triangle_membership():
    assert geo.in_triangle(114, 40, 108, 40)
    assert not geo.in_triangle(100, 40, 108, 40)
    assert not geo.in_triangle(114, 50, 108, 40)
    assert geo.in_triangle(120, 36, 108, 40)  # a post is on the boundary


def test_point_line_distance():
    assert geo.point_line_distance(110, 43, 100, 40, 120, 40) == pytest.approx(3)


def _frame(players):
    return pd.DataFrame(players, columns=["shot_id", "x", "y", "teammate", "is_keeper"])


def _shot(x=108.0, y=40.0):
    return pd.DataFrame({"shot_id": ["s"], "x": [x], "y": [y]})


def test_open_goal_empty_frame_is_fully_open():
    out = position_level(_shot(), _frame([]))
    assert out.loc[0, "open_goal_frac"] == 1.0


def test_open_goal_one_player_matches_analytic_value():
    # Player 6 yd in front of a central shot: shadow 2 * asin(0.4 / 6) of a 2 * atan(4 / 12) mouth.
    out = position_level(_shot(), _frame([("s", 114.0, 40.0, False, False)]))
    expected = 1 - 2 * math.asin(0.4 / 6) / (2 * math.atan(4 / 12))
    assert out.loc[0, "open_goal_frac"] == pytest.approx(expected, abs=1e-12)


def test_open_goal_ignores_players_behind_shooter():
    out = position_level(_shot(), _frame([("s", 100.0, 40.0, False, False)]))
    assert out.loc[0, "open_goal_frac"] == 1.0


def test_open_goal_overlapping_shadows_are_not_double_counted():
    one = position_level(_shot(), _frame([("s", 114.0, 40.0, False, False)]))
    two = position_level(_shot(), _frame([("s", 114.0, 40.0, False, False), ("s", 114.0, 40.0, True, False)]))
    assert two.loc[0, "open_goal_frac"] == pytest.approx(one.loc[0, "open_goal_frac"])


def test_pressure_one_opponent_straight_towards_goal():
    out = position_level(_shot(), _frame([("s", 110.0, 40.0, False, False)]))
    assert out.loc[0, "pressure_front"] == pytest.approx(0.6)
    for g in ("pressure_front_diag", "pressure_side", "pressure_back_diag", "pressure_back"):
        assert out.loc[0, g] == 0
    assert out.loc[0, "nearest_opp_dist"] == pytest.approx(2)
    assert out.loc[0, "n_opp_within_5"] == 1


def test_pressure_teammates_do_not_count():
    out = position_level(_shot(), _frame([("s", 110.0, 40.0, True, False)]))
    assert out.loc[0, "pressure_front"] == 0
    assert out.loc[0, "nearest_opp_dist"] == geo.NEAREST_CAP


def test_pressure_sector_numbering_and_mirroring():
    # Sector 0 points at goal, numbering counter-clockwise in (x, y): +y is sector 2, behind is 4.
    sx, sy = np.array([108.0]), np.array([40.0])
    assert geo.pressure_sector(np.array([110.0]), np.array([40.0]), sx, sy)[0] == 0
    assert geo.pressure_sector(np.array([108.0]), np.array([42.0]), sx, sy)[0] == 2
    assert geo.pressure_sector(np.array([106.0]), np.array([40.0]), sx, sy)[0] == 4
    assert geo.pressure_sector(np.array([108.0]), np.array([38.0]), sx, sy)[0] == 6
    rng = np.random.default_rng(0)
    px, py = rng.uniform(95, 120, 500), rng.uniform(20, 60, 500)
    sx, sy = rng.uniform(95, 115, 500), rng.uniform(20, 60, 500)
    a = geo.pressure_sector(px, py, sx, sy)
    b = geo.pressure_sector(px, geo.mirror_y(py), sx, geo.mirror_y(sy))
    assert np.array_equal(b, geo.mirror_sector(a))


def test_keeper_features_and_fallback():
    with_gk = position_level(_shot(), _frame([("s", 119.0, 41.0, False, True)]))
    r = with_gk.iloc[0]
    assert r.gk_present and r.gk_in_triangle
    assert r.gk_depth == pytest.approx(1)
    assert r.gk_dist_to_goal == pytest.approx(math.hypot(1, 1))
    assert r.gk_dist_to_shot == pytest.approx(math.hypot(11, 1))
    assert r.gk_offset_from_line == pytest.approx(1)

    no_gk = position_level(_shot(), _frame([("s", 119.0, 41.0, True, True)]))  # own keeper only
    r = no_gk.iloc[0]
    assert not r.gk_present and not r.gk_in_triangle
    assert (r.gk_dist_to_goal, r.gk_offset_from_line, r.gk_depth) == (0, 0, 0)
    assert r.gk_dist_to_shot == pytest.approx(12)


def test_triangle_counts_exclude_keeper():
    out = position_level(_shot(), _frame([
        ("s", 114.0, 40.0, False, False), ("s", 119.0, 40.0, False, True), ("s", 113.0, 39.0, True, False),
    ]))
    r = out.iloc[0]
    assert (r.n_opp_in_triangle, r.n_team_in_triangle, r.gk_in_triangle) == (1, 1, True)


def test_box_and_triangle_grids():
    assert geo.box_grid().shape == (18 * 44, 2)
    u, v = geo.grid_in_triangle(16)
    assert len(u) == 136 and np.all(u + v <= 1)


def test_pressure_group_folds_the_eight_sectors():
    """Away from boundaries, the folded group equals PRESSURE_GROUPS applied to the sector."""
    rng = np.random.default_rng(3)
    px, py = rng.uniform(95, 120, 5000), rng.uniform(20, 60, 5000)
    sx, sy = rng.uniform(95, 115, 5000), rng.uniform(20, 60, 5000)
    sector = geo.pressure_sector(px, py, sx, sy)
    fold = {k: g for g, ks in enumerate(geo.PRESSURE_GROUPS.values()) for k in ks}
    assert np.array_equal(geo.pressure_group(px, py, sx, sy), np.vectorize(fold.get)(sector))


def test_pressure_group_is_mirror_symmetric_on_a_boundary():
    import math

    sx, sy = np.array([100.0]), np.array([30.0])
    to_goal = math.atan2(10.0, 20.0)
    for k in range(8):  # every sector boundary
        a = to_goal + math.pi / 8 + k * math.pi / 4
        px, py = sx + 2 * math.cos(a), sy + 2 * math.sin(a)
        assert geo.pressure_group(px, py, sx, sy)[0] == geo.pressure_group(px, geo.mirror_y(py), sx, geo.mirror_y(sy))[0]

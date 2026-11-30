"""Pitch geometry for the features (definitions in ``docs/features.md``).

Everything here is vectorised numpy over aligned arrays. A typical call passes, for every
freeze-frame row, the row's player position and its shot's position, so one call covers
all ~1.3M dev freeze-frame rows. Coordinates are kloppy's StatsBomb frame in yards,
attacking towards x = 120.
"""

from __future__ import annotations

import numpy as np

GOAL_X = 120.0
GOAL_Y = 40.0
POST_LOW, POST_HIGH = 36.0, 44.0
PITCH_WIDTH = 80.0
# Kloppy's half-cell shift puts five dev shots up to 0.5 yd past the line; clip before geometry.
X_CLIP = 119.95

PRESSURE_RADIUS = 5.0
N_SECTORS = 8
# Mirror-symmetric folding of the eight sectors (k and (8 - k) % 8 share a group).
PRESSURE_GROUPS = {
    "pressure_front": (0,),
    "pressure_front_diag": (1, 7),
    "pressure_side": (2, 6),
    "pressure_back_diag": (3, 5),
    "pressure_back": (4,),
}
SHADOW_RADIUS = 0.4
NEAREST_CAP = 20.0

BOX_X0, BOX_Y0, BOX_Y1 = 102.0, 18.0, 62.0


def clip_x(x: np.ndarray) -> np.ndarray:
    return np.minimum(np.asarray(x, dtype=float), X_CLIP)


def distance(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Distance from the shot to the goal centre (120, 40)."""
    return np.hypot(GOAL_X - clip_x(x), GOAL_Y - np.asarray(y, dtype=float))


def goal_bearings(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Bearings from the shot to the low post (y = 36) and the high post (y = 44).

    With x < 120 both lie in (-pi/2, pi/2) and the low-post bearing is the smaller one.
    """
    xc, y = clip_x(x), np.asarray(y, dtype=float)
    return np.arctan2(POST_LOW - y, GOAL_X - xc), np.arctan2(POST_HIGH - y, GOAL_X - xc)


def angle(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Visible goal-mouth angle in radians."""
    lo, hi = goal_bearings(x, y)
    return np.abs(hi - lo)


def _cross(ox, oy, ax, ay, bx, by):
    return (ax - ox) * (by - oy) - (ay - oy) * (bx - ox)


def in_triangle(px, py, ax, ay, bx=GOAL_X, by=POST_LOW, cx=GOAL_X, cy=POST_HIGH, eps: float = 1e-9) -> np.ndarray:
    """Whether (px, py) lies in triangle a-b-c, boundary included (by default: shot to posts)."""
    d1 = _cross(ax, ay, bx, by, px, py)
    d2 = _cross(bx, by, cx, cy, px, py)
    d3 = _cross(cx, cy, ax, ay, px, py)
    has_neg = np.asarray((d1 < -eps) | (d2 < -eps) | (d3 < -eps))
    has_pos = np.asarray((d1 > eps) | (d2 > eps) | (d3 > eps))
    return np.logical_not(has_neg & has_pos)


def point_line_distance(px, py, ax, ay, bx, by) -> np.ndarray:
    """Unsigned distance from p to the infinite line through a and b (a != b)."""
    return np.abs(_cross(ax, ay, bx, by, px, py)) / np.hypot(bx - ax, by - ay)


def pressure_sector(px, py, sx, sy) -> np.ndarray:
    """Sector 0..7 of player p around shot s, sector 0 centred on the direction to goal.

    Numbered counter-clockwise in (x, y). Players exactly on the shot get sector 0.
    """
    sxc = clip_x(sx)
    to_goal = np.arctan2(GOAL_Y - sy, GOAL_X - sxc)
    rel = np.arctan2(py - sy, px - sxc) - to_goal
    rel = (rel + np.pi) % (2 * np.pi) - np.pi
    sector = np.floor((rel + np.pi / N_SECTORS) / (2 * np.pi / N_SECTORS)).astype(int) % N_SECTORS
    on_shot = (px == sxc) & (py == sy)
    return np.where(on_shot, 0, sector)


def mirror_sector(sector: np.ndarray) -> np.ndarray:
    return (N_SECTORS - np.asarray(sector)) % N_SECTORS


# Decimals kept when snapping angles and distances before a threshold or bin. Mirrored inputs
# (y -> 80 - y) reproduce the geometry only to ~1e-14; snapping makes both land on the same side.
SNAP_DECIMALS = 9


def pressure_group(px, py, sx, sy) -> np.ndarray:
    """Folded pressure group 0..4 (front, front-diagonal, side, back-diagonal, back).

    The same as folding the eight sectors of ``pressure_sector`` into
    ``PRESSURE_GROUPS``, but computed from the absolute angle to the goal direction, so a
    player exactly on a sector boundary lands in the same group as its mirror image.
    """
    sxc = clip_x(sx)
    to_goal = np.arctan2(GOAL_Y - sy, GOAL_X - sxc)
    rel = np.arctan2(py - sy, px - sxc) - to_goal
    rel = np.round(np.abs((rel + np.pi) % (2 * np.pi) - np.pi), SNAP_DECIMALS)
    group = np.minimum(np.floor((rel + np.pi / N_SECTORS) / (2 * np.pi / N_SECTORS)).astype(int), 4)
    on_shot = (px == sxc) & (py == sy)
    return np.where(on_shot, 0, group)


def open_goal_fraction(
    shot_idx: np.ndarray, px: np.ndarray, py: np.ndarray, sx: np.ndarray, sy: np.ndarray, n_shots: int,
    radius: float = SHADOW_RADIUS,
) -> np.ndarray:
    """Share of each shot's goal-mouth angle not covered by players' angular shadows.

    ``shot_idx[i]`` is the shot (0..n_shots-1) of player row i, and ``sx, sy`` are per
    *shot*. Players count only when nearer the goal line than the shooter and not beyond it.
    Each is a disc of ``radius``; the union of shadows is clipped to the goal mouth.
    """
    sxc = clip_x(sx)
    lo, hi = goal_bearings(sxc, sy)
    width = hi - lo
    ox, oy = sxc[shot_idx], np.asarray(sy, dtype=float)[shot_idx]
    keep = (px > ox) & (px < GOAL_X + radius)
    if not keep.any():
        return np.ones(n_shots)
    g = shot_idx[keep]
    dx, dy = px[keep] - ox[keep], py[keep] - oy[keep]
    d = np.hypot(dx, dy)
    centre = np.arctan2(dy, dx)
    half = np.arcsin(np.minimum(1.0, radius / np.maximum(d, 1e-12)))
    start = np.maximum(centre - half, lo[g])
    end = np.minimum(centre + half, hi[g])
    ok = end > start
    g, start, end = g[ok], start[ok], end[ok]
    covered = np.zeros(n_shots)
    if len(g):
        # Union length per shot: sort by (shot, start), then a running maximum of interval
        # ends. Offsetting each shot by 10 rad (> pi) keeps the running max inside its shot.
        order = np.lexsort((start, g))
        g, start, end = g[order], start[order], end[order]
        off = g * 10.0
        s, e = start + off, end + off
        prev_max = np.concatenate([[-np.inf], np.maximum.accumulate(e)[:-1]])
        piece = np.maximum(0.0, e - np.maximum(s, prev_max))
        covered = np.bincount(g, weights=piece, minlength=n_shots)
    return np.clip(1.0 - covered / width, 0.0, 1.0)


def grid_in_triangle(n: int = 16) -> tuple[np.ndarray, np.ndarray]:
    """Fixed barycentric grid (u, v) with u + v <= 1, used for 360 visible fractions."""
    c = (np.arange(n) + 0.5) / n
    u, v = np.meshgrid(c, c, indexing="ij")
    keep = (u + v) <= 1.0
    return u[keep], v[keep]


def box_grid() -> np.ndarray:
    """1-yd cell centres of the penalty area x in [102, 120], y in [18, 62]: (792, 2)."""
    xs = BOX_X0 + 0.5 + np.arange(int(GOAL_X - BOX_X0))
    ys = BOX_Y0 + 0.5 + np.arange(int(BOX_Y1 - BOX_Y0))
    gx, gy = np.meshgrid(xs, ys, indexing="ij")
    return np.column_stack([gx.ravel(), gy.ravel()])


def in_box(px, py) -> np.ndarray:
    return (px >= BOX_X0) & (px <= GOAL_X) & (py >= BOX_Y0) & (py <= BOX_Y1)


def mirror_y(y):
    return PITCH_WIDTH - np.asarray(y, dtype=float)

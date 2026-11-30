# Features

Part of the pre-registration (`docs/preregistration.md`). These definitions are fixed before
any model is scored. Code: `src/openxg/geometry.py`, `src/openxg/features.py` and, for T3,
`src/openxg/threesixty.py`.

## Conventions

- Coordinates are in kloppy's StatsBomb frame, in yards, on a 120 × 80 pitch. Every shot
  attacks towards x = 120. The goal centre is G = (120, 40) and the posts are at (120, 36)
  and (120, 44).
- The shot location is (x, y). Before any geometry, x is clipped to at most 119.95: five dev
  shots lie up to 0.5 yd past the line because of kloppy's half-cell shift. Call the clipped
  value xc.
- **Opponents** are freeze-frame players with `teammate == False`. The **keeper** is the
  opponent with `is_keeper == True`; if there are several, the one nearest G.
- The shooter is not in event freeze frames.
- **Mirror:** under y → 80 − y, with Left Foot ↔ Right Foot, every feature below is
  unchanged.
- Every value is computed from the shot's own row and its own freeze frame only. Nothing
  comes from after the shot or from another shot.
- Categorical values are strings, with missing values stored as `"none"`. Every other
  feature is float64 or bool. No modelled feature is ever NaN; missing information is
  filled and paired with a flag.
- **Numerical precision (Amendment 2).** Every float feature is rounded to 6 decimals, and
  distances and angles are snapped to 9 decimals before any threshold (5 yd, sector
  boundaries). A mirrored shot reproduces the geometry only to about 1e-14, and trees can
  split between values one rounding unit apart. This makes a shot's features bit-identical
  to its mirror image's, which `tests/test_features.py` checks on every dev shot.

## T0: any shot

| feature | definition | units | fill |
|---|---|---|---|
| `distance` | hypot(120 − xc, 40 − y) | yd | — |
| `angle` | \|atan2(44 − y, 120 − xc) − atan2(36 − y, 120 − xc)\|: the visible goal-mouth angle | rad | — |
| `is_female` | `gender == "female"` | bool | — |

Hand-checked values: the shot (108, 40) has distance 12 and angle 0.6435; the shot (114, 30)
has distance 11.662 and angle 0.3805.

## T1 = T0 + StatsBomb annotations

| feature | definition | type | fill |
|---|---|---|---|
| `body_part` | Right Foot or Left Foot → `Foot`; `Head`; `Other` | cat | `"none"` |
| `inverted_foot` | (Right Foot and y < 40) or (Left Foot and y > 40) | bool | False |
| `technique` | StatsBomb shot technique | cat | `"none"` |
| `shot_type` | Open Play, Free Kick, Corner, Kick Off | cat | `"none"` |
| `play_pattern` | StatsBomb play pattern | cat | `"none"` |
| `assist_type` | type of the key pass (Open Play, Corner, Free Kick, Throw-in, …) | cat | `"none"` (unassisted) |
| `assist_style` | cross / through_ball / cut_back / other | cat | `"none"` |
| `assist_height` | Ground / Low / High Pass | cat | `"none"` |
| `first_time` | StatsBomb flag | bool | False |
| `under_pressure` | StatsBomb flag | bool | False |
| `is_rebound` | a previous shot in the same possession and period | bool | — |
| `secs_since_prev_shot_capped` | seconds since that shot, capped at 30 | s | 30 when there is no previous shot |
| `goal_diff` | team score − opponent score before the shot, clipped to [−3, 3] | goals | — |

Left out on purpose: `open_goal`, `one_on_one`, `follows_dribble` and `aerial_won`.
`open_goal` and `one_on_one` are annotator judgements; the other two were not in the
proposal.

## Position features (in T2 and TR)

Computed from (xc, y) and the shot's event freeze frame.

**Goalkeeper.**

| feature | definition | units | fill when no keeper |
|---|---|---|---|
| `gk_present` | an opposing keeper is in the frame | bool | False |
| `gk_dist_to_goal` | keeper to G | yd | 0 (keeper placed at G) |
| `gk_dist_to_shot` | keeper to the shot | yd | `distance` |
| `gk_offset_from_line` | perpendicular distance from the keeper to the line through the shot and G | yd | 0 |
| `gk_depth` | 120 − keeper x | yd | 0 |

**Players between ball and goal.** The triangle has corners at the shot, (120, 36) and
(120, 44). A point on the boundary counts as inside.

| feature | definition |
|---|---|
| `n_opp_in_triangle` | opponents inside the triangle, keeper excluded |
| `n_team_in_triangle` | teammates inside the triangle |
| `gk_in_triangle` | the keeper is inside the triangle (False when absent) |

**Pressure on the shooter.** Adapted from the player pressure map of Gu et al. (2024).

- Freeze frames don't show which way the shooter faces, so directions are measured
  relative to the direction from the shot to G.
- An opponent (keeper included) at distance d < R = 5 yd falls in one of eight 45° sectors.
  Sector 0 is centred on the goal direction, and sectors are numbered counter-clockwise in
  (x, y).
- Each opponent contributes 1 − d/R to its sector. An opponent at d = 0 goes to sector 0.
- Under mirroring, sector k maps to sector (8 − k) mod 8. So that left and right count the
  same, the sectors are folded into five groups. The code computes the group directly from
  the absolute angle to the goal direction (group = ⌊(|θ| + 22.5°) / 45°⌋, capped at 4), so a
  player exactly on a sector boundary lands in the same group as its mirror image:

| feature | sectors |
|---|---|
| `pressure_front` | 0 |
| `pressure_front_diag` | 1 + 7 |
| `pressure_side` | 2 + 6 |
| `pressure_back_diag` | 3 + 5 |
| `pressure_back` | 4 |
| `nearest_opp_dist` | distance to the nearest opponent (keeper included), capped at 20 yd; 20 when there are none |
| `n_opp_within_5` | opponents (keeper included) within 5 yd |

**Open part of the goal.**

| feature | definition | fill |
|---|---|---|
| `open_goal_frac` | the share of the goal-mouth angle, seen from the shot, not covered by any player's angular shadow | 1.0 for an empty frame |

How the shadows are computed:

- Players of both teams count, the keeper included, but only those nearer the goal line
  than the shooter and not beyond it (xc < x_p < 120.4).
- Each player is a disc of radius r = 0.4 yd.
- A shadow is centred at atan2(y_p − y, x_p − xc), with half-width asin(min(1, r/d_p)).
- The shadows are merged into a union and intersected with the goal-mouth interval.

## Feature sets

- **T0** = {`distance`, `angle`, `is_female`}
- **T1** = T0 + the T1 table
- **T2** = T1 + all the position features
- **TR** = T0 + all the position features. This satisfies
  `set(TR) == set(T0) | (set(T2) − set(T1))`.
- **T3** = T2 + the 360 features below

## T3: 360 features (shots with a 360 shot frame only)

**Source and coordinates.**

- The 360 data provide, per event, the visible players (`teammate`, `actor`, `keeper`,
  location) and the camera's `visible_area` polygon V.
- Locations are moved into the shots' frame with the same half-cell shift kloppy applied to
  that match's shots. This is checked against kloppy's own 360 loader.
- The **actor** (the shooter, or the passer in a key-pass frame) is excluded from player
  counts.

**Fixed grids.**

- **Triangle grid:** the points A + u(B − A) + v(C − A) with u and v in
  {(i + 0.5)/16 : i = 0…15} and u + v ≤ 1. Here A is the shot and B and C are the posts.
- **Box grid:** the penalty area x ∈ [102, 120], y ∈ [18, 62], sampled at 1-yd cell centres
  (18 × 44 points).
- A grid point is visible when it lies inside V.

| feature | definition | fill |
|---|---|---|
| `tri_visible_frac` | share of the triangle grid that is visible in the shot frame | — |
| `box_visible_frac` | share of the box grid that is visible in the shot frame | — |
| `n_opp_in_tri_vis` | 360 opponents (keeper excluded) inside the triangle | — |
| `n_opp_visible` | 360 opponents in the shot frame, keeper included | — |
| `n_team_visible` | 360 teammates in the shot frame, actor excluded | — |
| `kp_frame_present` | the shot has a key pass with a 360 frame that contains its actor | False |
| `kp_n_opp_goal_side` | in the key-pass frame, opponents (keeper excluded) whose x is greater than the passer's x | 0 |
| `kp_n_opp_in_box` | in the key-pass frame, opponents (keeper excluded) inside the penalty area | 0 |
| `kp_box_visible_frac` | share of the box grid that is visible in the key-pass frame | 0 |

Each count is paired with a visible fraction, so the model can tell "no defender there"
apart from "the camera couldn't see there". As the proposal says, a missing defender tells
us nothing if the camera could not see that area.

# Brief A: feature sets and 360 data (Jonah, branch `a/features`)

**Read `docs/plan/00_shared_context.md` first.** It defines the data, the contracts you
must produce (§6.1) and the rules (§8). This brief says what to build and how we know it's done.

## Goal

Turn the shot table and freeze frames into the model inputs for feature sets T0, T1, T2 and
TR from the proposal (Table 1), so that B can train on them. Then prepare the 360 stretch
study (T3) by loading the 360 data and freezing the T3 feature spec before anyone looks at
results.

## Files you own

`src/openxg/features.py`, `src/openxg/geometry.py` (if you split out geometry),
`src/openxg/threesixty.py`, `tests/test_features.py`, `tests/test_geometry.py`,
`tests/test_threesixty.py`, `docs/features.md`, `docs/t3_features.md`. Shared files
(`config.py`, `__main__.py`, `pyproject.toml`) are append-only, in your own block.

## What to build

### Feature definitions

All sets include `is_female` (from `gender`). Use the geometry conventions in §7 of the
shared context.

**T0** (any shot): `distance`, `angle`, `x`, `abs_y_offset = abs(y - 40)`, `is_female`.
Keep raw `y` out of T0 so the mirrored-shot check holds. Foot side enters only through
`body_part` in T1.

**T1** = T0 + the StatsBomb annotations listed in the proposal, and nothing more:
- categorical: `body_part`, `technique`, `shot_type`, `play_pattern`, `assist_type`,
  `assist_style`, `assist_height` (None → `"none"`)
- bool: `first_time`, `under_pressure`, `is_rebound` (= `prev_shot_same_possession`)
- float: `secs_since_prev_shot_capped` (NaN → 30, cap at 30), `goal_diff` =
  `team_score_before - opp_score_before`, clipped to [-3, 3]
- Leave `open_goal`, `one_on_one`, `follows_dribble` and `aerial_won` out of T1. If you
  want to test them, add a separately named set (e.g. `T1x`) and say so in the PR.

For body part and mirroring: if you want foot side relative to the shot side (e.g.
"strong-side foot"), derive it as a separate feature that flips correctly under mirroring.
`body_part` stays as is.

**Position features** (go into both T2 and TR). They come only from `x, y` and that shot's
freeze frame. Fix every constant below (or your documented alternative) in
`docs/features.md` **before** B scores models on them.
- Goalkeeper (opposing, `is_keeper & ~teammate`): `gk_present` (bool), `gk_dist_to_goal`
  (to (120, 40)), `gk_dist_to_shot`, `gk_offset_from_line` (perpendicular distance from the
  keeper to the line from the shot to the goal centre, unsigned), `gk_depth = 120 - gk_x`.
  When the keeper is missing (101 shots), set `gk_present = False` and fill the others with
  documented constants (e.g. a keeper standing on the goal line centre). **No NaN.**
- Players between ball and goal: `n_opp_in_triangle` (opponents excluding the keeper inside
  the triangle shot → post (120, 36) → post (120, 44)), `n_team_in_triangle`,
  `gk_in_triangle` (bool).
- Pressure on the shooter (adapted from the player pressure map of Gu et al. 2024): eight
  45° sectors around the shot location. Sector 0 is centred on the direction **to the goal
  centre** (freeze frames don't show which way the shooter faces). Number the sectors
  counter-clockwise. Value per sector = Σ over opponents in that sector within R = 5 yd of
  `(1 - d / R)`, giving `pressure_s0 … pressure_s7`. Also `nearest_opp_dist` (cap at 20)
  and `n_opp_within_5`. Under mirroring `y → 80 - y`, sector *k* maps to sector
  `(8 - k) % 8`. A test must check this.
- Open goal: `open_goal_frac` = the fraction of the goal-mouth angle (seen from the shot)
  **not** covered by any player's angular shadow. Model each player (both teams, keeper
  included) as a disc of radius r = 0.4 yd, and count only players closer to the goal line
  than the shooter. With an empty freeze frame the value is 1.0.

**T2** = T1 + position features. **TR** = T0 + position features (no StatsBomb
annotations, so it can run on our own tracking data from P1). This has to satisfy the
contract `set(TR) == set(T0) | (set(T2) - set(T1))`.

### Code

- `build_features(shots, freeze_frames) -> DataFrame`: pure; rows in input order; one row
  per shot including penalties (penalties' position features may be filled constants;
  they're never modelled).
- `FEATURE_SETS`, `CATEGORICAL` as in contract §6.1.
- `python -m openxg features`: builds dev features from `data/processed/` and test
  features from `data/locked/`. Read the parquet paths directly, not through `final=True`
  loaders; this is the builder exception in shared rule 1, so print only row counts for the
  test side. Writes `data/processed/features_dev.parquet` and
  `data/locked/features_test.parquet`, and prints the runtime. Vectorise or
  group by shot: a full build should take well under 5 minutes.
- `reports/features_summary.csv` (dev only): per feature, mean, min/max, % filled, and goal
  rate by decile for numeric features. It's a sanity check, not a tuning tool.

### 360 (week 3–4: "start 360 features")

- `python -m openxg data --with-360` already exists; run it. Commit nothing from `data/`.
- `threesixty.py`: for each **dev** match with 360 data (`matches.has_360`, excluding
  `final_test_ids()`), read `data/raw/open-data/data/three-sixty/{match_id}.json` and keep
  the frames whose `event_uuid` is a shot in `shots_dev` or the shot's `key_pass_id`.
  Raw 360 entries look like `{event_uuid, visible_area: [x1, y1, x2, y2, ...],
  freeze_frame: [{teammate, actor, keeper, location}]}`. Unlike event freeze frames, these
  have no player ids, and they include the actor.
- Put 360 locations in the same frame as the shots. Check your shift against kloppy:
  load one match with `statsbomb.load(..., three_sixty_data=...)` and compare.
- Outputs: `data/processed/threesixty_frames_dev.parquet` (`event_uuid, shot_id, kind
  ['shot'|'key_pass'], x, y, teammate, actor, keeper`) and
  `data/processed/threesixty_visible_dev.parquet` (`shot_id, kind, polygon as a list of
  points`).
- `docs/t3_features.md`: the exact T3 definitions **before any T3 model is trained**.
  Cover defenders counted only inside the camera's visible area (and a flag saying whether
  the shot→goal triangle is fully visible), and the defence at the final pass (opponents
  goal-side of the ball and in the box at key-pass time). Commit it in its own commit; the
  history is our evidence that it came first. Implementing the T3 columns is optional this
  week.

## Success criteria (done means all of these are true)

1. `python -m openxg features` runs from a clean `main` + your branch and writes
   `features_dev.parquet` with **96,737 rows**, same `shot_id` order as `shots_dev`, unique
   `shot_id`, plus `features_test.parquet` in `data/locked/`.
2. `FEATURE_SETS` has T0, T1, T2 and TR. Every set contains `is_female`, and none contains
   an id, `competition_id`, `is_goal`, `statsbomb_xg` or any column in
   `shots.FORBIDDEN_COLUMNS`. `set(TR) == set(T0) | (set(T2) - set(T1))` is asserted in a
   test.
3. No NaN in any `FEATURE_SETS` column for non-penalty shots (test). Categoricals are
   strings in `CATEGORICAL`; every other feature is float64 or bool (test).
4. Geometry tests use hand-computed cases:
   - `distance(108, 40) == 12`, `angle(108, 40) ≈ 0.6435`, `distance(114, 30) ≈ 11.662`,
     `angle(114, 30) ≈ 0.3805`
   - a defender at (114, 40) is in the triangle for a shot at (108, 40); one at (100, 40)
     or (114, 50) is not
   - `open_goal_frac == 1.0` with an empty frame; it drops when a player stands on the
     shot–goal line, and matches an analytic value for one player at a known spot
   - pressure: one opponent 2 yd straight towards goal puts 0.6 in sector 0 and 0 in every
     other sector
   - keeper fallback values when there's no keeper
5. **Mirror test**: for every fixture match in `tests/conftest.py`, mirroring shots and
   freeze frames (`y → 80 - y`) leaves every feature unchanged, except pressure sectors,
   which permute `k → (8 - k) % 8`, and any explicitly foot-sided feature, which flips.
6. **Purity test**: computing features for each fixture shot alone (its row plus its own
   freeze frame) gives exactly the same row as the full build. Changing another shot's freeze
   frame changes nothing for this shot.
7. Build is deterministic (identical file hash on rerun, test or documented check) and
   finishes in < 5 minutes on a laptop.
8. `reports/features_summary.csv` exists. Goal rate falls with distance deciles and rises
   with `angle` and `open_goal_frac` deciles; if not, investigate before merging.
9. `docs/features.md` lists every feature: definition, units, fill value, and which sets
   use it.
10. 360: `threesixty.py` produces the two 360 tables for dev shots only, with a test that no
    final-test match id appears. The test also checks the coordinate frame on one match
    against kloppy. `docs/t3_features.md` is committed **before** any T3 scores exist.
11. All existing tests plus yours pass (`python -m pytest`). Merged as small PRs: M1 = T0 +
    T1 + CLI, M2 = position features (T2/TR), M3 = 360 + T3 spec.

## Out of scope for you

Training models, calibration, evaluation metrics, and changing `shots.py` (frozen; ask the
team first).

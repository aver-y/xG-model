# OpenXG weeks 2–4: shared context (read this first)

> **Superseded in part (Nov 20).** `docs/preregistration.md` and `docs/features.md` are now
> authoritative; they answer the proposal feedback. Changes to the contracts below:
>
> - **T0** is `distance`, `angle`, `is_female`, without `x` or `abs_y_offset`, so the
>   LightGBM monotone constraints on distance and angle mean something.
> - **Mirror-invariant features.** `body_part` ∈ {Foot, Head, Other} plus `inverted_foot`.
>   The eight pressure sectors are folded into five symmetric groups.
> - **Nested LOCO tuning.** Calibrators are fitted on the inner out-of-fold predictions.
> - **Headline metric.** Per-competition calibration intercept and slope, meta-analysed,
>   replace the 5% aggregate-goals target. Pooled LOCO Brier is still the tuning score.
> - **Ownership follows the proposal (Section 5).** A: features, 360 data, the 360 and
>   robustness studies. B: models, calibration, the release. C: the evaluation protocol,
>   the metrics, the StatsBomb comparison and the checks. Each person commits their own part.
>
> Everything else (data facts, geometry, rules in §8) still holds.

This file is the common context for three people (and their coding agents) working in
parallel on three branches off `main`. Each person also has a brief:
`A_features.md` (Jonah), `B_models.md` (Avery), `C_evaluation.md` (Austin).
If anything in a brief conflicts with this file, this file wins. Change this file only by a
PR that all three people approve.

## 1. The project in one paragraph

OpenXG is a course project (COMP 5118, Carleton; lab sub-project "P2-a") to build an open,
**calibrated** expected-goals (xG) model: P(shot becomes a goal | situation). Later lab
projects *sum* xG values, so calibration matters more than ranking. The model must work on
**competitions it never saw**, so all evaluation holds out whole competitions. Data:
StatsBomb open data, pinned to commit `4b73468` (file `DATA_VERSION`), loaded with kloppy
3.19.1. We compare against StatsBomb's own closed model (`statsbomb_xg`) on the same shots.

## 2. Who does what (weeks 2–4)

| Person | Branch | Owns | Proposal milestone |
|---|---|---|---|
| A — Jonah | `a/features` | feature sets T0, T1, T2, TR; 360 data loading; T3 spec | wk 2 features; wk 3 start 360 |
| B — Avery | `b/models` | logistic regression, LightGBM, tuning, calibration (none/Platt/isotonic), penalties, saved models, predictions file | wk 3 models; wk 4 calibration |
| C — Austin | `c/evaluation` | leave-one-competition-out folds, metrics, bootstrap CIs, calibration tables & reliability plots, subgroup checks, StatsBomb xG scoring, week-4 check-in report | wk 2 evaluation code; wk 4 check-in |

The three pieces meet only through the **contracts in §6**. Code against the contract, not
against another branch's internals.

## 3. Merge plan

Merge small PRs often; rebase your branch on `main` after every merge. Each PR must pass
`python -m pytest` on its own.

| Milestone | A (features) | B (models) | C (evaluation) |
|---|---|---|---|
| **M1**: unblock others, aim for first 1–2 days | `features.py` with T0 + T1, `FEATURE_SETS`, `python -m openxg features` | model code against the T0 reference formulas (§7), no merge needed yet | `loco_folds`, metrics, bootstrap; scores `statsbomb_xg` and constant baselines |
| **M2**: end of week 3 | T2 + TR position features | LR + LightGBM, tuned, uncalibrated predictions for T0–T2, TR | calibration tables, reliability plots, subgroups, paired comparisons |
| **M3**: end of week 4 (check-in) | 360 loader; `docs/t3_features.md` frozen | calibration (Platt, isotonic), all 24 configs in `predictions_dev.parquet`, saved models | `reports/checkin_week4.md` generated from B's predictions |

Merge order inside a milestone: C's folds before B's tuning; A's features before B's final
runs. B can develop against T0 computed with §7 formulas, then switch to `features.py` once
A's M1 lands.

## 4. Repository facts

- Windows + PowerShell for Jonah (Git Bash also available); code must stay cross-platform
  (use `pathlib`, no shell-specific scripts). Python 3.11, venv in `.venv`,
  `pip install -e ".[dev]"`.
- Entry point: `python -m openxg <command>` (`src/openxg/__main__.py`). There is a Makefile
  wrapper but `make` is not installed on every machine; the CLI is the real interface.
- Data lives under `data/` in the repo (git-ignored; override with `OPENXG_DATA_DIR`).
  Paths are in `src/openxg/config.py`.
- Existing modules: `config.py` (paths), `fetch.py` (pinned checkout), `matches.py`
  (manifest + final-test split), `shots.py` (shot extraction; **frozen**, see §8),
  `build.py` (per-match build with cache), `io.py` (loaders), `summary.py`.
- Loaders: `from openxg.io import load_shots, load_freeze_frames, load_statsbomb_xg, load_matches`.
- 18 tests in `tests/` (leakage, score state, coordinates, integrity, determinism). They
  must keep passing.

### Shared files: append only, in your own block

Three files will be touched by everyone. To keep merge conflicts trivial, add to them only
in a block marked with your letter, and use exactly these dependency pins:

- `pyproject.toml` dependencies: A adds nothing new unless needed; B adds
  `"scikit-learn==1.8.0"`, `"lightgbm==4.6.0"`; C adds `"scikit-learn==1.8.0"`,
  `"matplotlib==3.10.9"`. (Duplicate `scikit-learn` lines across branches: keep one when merging.)
- `src/openxg/config.py`: append paths under a `# --- A: features ---` / `# --- B: models ---`
  / `# --- C: evaluation ---` comment.
- `src/openxg/__main__.py`: each person adds their subcommands (A: `features`; B: `train`;
  C: `evaluate`, `report`) and extends `all` at the end of the chain.

## 5. Data facts (dev set, at `DATA_VERSION`)

- 3,961 matches in 80 competition-seasons. **166 matches are the locked final test**
  (AFCON 2023 1267/107, Euro 2024 55/282, Copa América 2024 223/282, Women's Euro 2025
  53/315). 3,795 dev matches.
- Dev shots: 96,737 rows = **95,677 non-penalty** (9,879 goals, 10.3%) + 1,060 penalties
  (76.7% scored). Shoot-out (period 5) shots are excluded from the table entirely.
- Every non-penalty dev shot has an event freeze frame (min 1, median 13 players). The
  shooter is **not** in the freeze frame. 101 shots have no opposing keeper in the frame.
- 22 dev competitions. Six are tiny (< 500 non-penalty shots): 35 Europa League (87),
  44 MLS (146), 81 Liga Profesional (56), 87 Copa del Rey (73), 116 NASL (50),
  1470 U20 World Cup (29). Champions League (16) has 561.
- Single-team seasons (`matches.single_team_season`, one team in ≥ 75% of a season's
  matches): Barcelona's La Liga 2004/05–2020/21, Arsenal 2003/04, Leverkusen, PSG, Inter
  Miami, one-match finals, old World Cups. Flagged, never dropped; results are also
  reported without them.
- 360 data exists for: Ligue 1 2021/22 & 2022/23, Bundesliga 2023/24, La Liga 2020/21,
  WC 2022, MLS 2023, Women's Euro 2022, Euro 2020, WWC 2023 (dev) and three of the four
  test tournaments. It is **not downloaded yet** (`python -m openxg data --with-360`).

### `shots_dev.parquet` columns (one row per shot, sorted by match_id, event_index)

| column | type | notes |
|---|---|---|
| `shot_id` | str | StatsBomb event UUID; primary key |
| `match_id`, `competition_id`, `season_id` | int | `competition_id` must **never** be a model input |
| `gender` | str | `"male"` / `"female"`; model input as `is_female` |
| `team_id`, `player_id` | int | not model inputs |
| `position` | str | shooter's position (e.g. "Center Forward"); for subgroup analysis only |
| `is_home` | bool | |
| `period`, `minute`, `second`, `timestamp_s`, `event_index`, `possession` | int/float | |
| `is_goal` | bool | **label** |
| `is_penalty` | bool | penalties are not modelled; they get one fixed rate |
| `x`, `y` | float | kloppy StatsBomb coords, see §7 |
| `shot_type` | str | Open Play, Free Kick, Penalty, Corner, Kick Off |
| `technique` | str | Normal, Half Volley, Volley, Lob, Overhead Kick, Backheel, Diving Header |
| `body_part` | str | Right Foot, Left Foot, Head, Other |
| `first_time`, `follows_dribble`, `aerial_won`, `open_goal`, `one_on_one`, `under_pressure` | bool | |
| `play_pattern` | str | Regular Play, From Free Kick, From Throw In, From Corner, From Counter, From Goal Kick, From Keeper, Other |
| `key_pass_id` | str/None | None (30%) = unassisted |
| `assist_type` | str/None | Open Play, Corner, Free Kick, Throw-in, Goal Kick, Kick Off |
| `assist_style` | str/None | cross, through_ball, cut_back, other |
| `assist_height` | str/None | Ground Pass, Low Pass, High Pass |
| `team_score_before`, `opp_score_before` | int | score before this shot (own goals included) |
| `prev_shot_same_possession` | bool | rebound proxy (8.4% of shots) |
| `secs_since_prev_shot`, `prev_shot_outcome` | float/str | NaN/None when no previous shot in the possession |
| `has_freeze_frame`, `n_freeze_frame` | bool/int | |

### `freeze_frames_dev.parquet` (long table)

`shot_id, x, y, teammate (bool), is_keeper (bool), player_id (Int64), position (str)` —
same coordinate frame as the shot. `is_keeper & ~teammate` is the opposing goalkeeper.

### `statsbomb_xg_dev.parquet`

`shot_id, statsbomb_xg`, same row order as `shots_dev`. For comparison only, **never a
feature**.

## 6. Contracts between branches

### 6.1 Feature table (A produces, B consumes)

- `python -m openxg features` writes `data/processed/features_dev.parquet` (and the
  test-set equivalent to `data/locked/features_test.parquet`).
- One row per row of `shots_dev.parquet`, **same order**, first column `shot_id`.
- `openxg.features.FEATURE_SETS: dict[str, list[str]]` with keys `"T0"`, `"T1"`, `"T2"`,
  `"TR"` (later `"T3"`). Every set contains `"is_female"`.
  `TR == T0 + [the position features of T2]`, i.e. `set(TR) == set(T0) | (set(T2) - set(T1))`.
- `openxg.features.CATEGORICAL: set[str]`: categorical columns, stored as strings, missing
  values as the string `"none"`. Every other feature is float64 or bool.
- **No NaN** in any column listed in `FEATURE_SETS` for non-penalty shots. Missing
  information is filled and paired with an explicit flag (e.g. `gk_present`).
- `openxg.features.build_features(shots, freeze_frames) -> DataFrame`: pure function; each
  row depends only on that shot's row and its own freeze-frame rows.

### 6.2 Folds (C produces, B consumes)

```python
from openxg.evaluation import loco_folds, SMALL_FOLD_MAX_SHOTS  # = 500
folds = loco_folds(shots)  # shots: non-penalty dev shots, in shots_dev order
# -> list[tuple[str, np.ndarray, np.ndarray]]: (fold_name, train_positions, test_positions)
```

- Fold unit = `competition_id`, all dev seasons pooled. Competitions with fewer than 500
  non-penalty dev shots are pooled into one fold named `"small"`; all others are named
  `str(competition_id)`. At `DATA_VERSION` that gives **17 folds** (16 competitions +
  `"small"`).
- Ordered by name as int with `"small"` last. Positions index into the input frame.
- Every shot is in exactly one test fold; train and test never share a competition.
- Until C's M1 merges, B may use `sklearn.model_selection.LeaveOneGroupOut` with the same
  groups; the result must be identical.

### 6.3 Predictions file (B produces, C consumes)

`data/processed/predictions_dev.parquet`, long format, one row per
(shot, model, feature_set, calibration):

| column | type | values |
|---|---|---|
| `shot_id` | str | |
| `match_id`, `competition_id` | int | |
| `fold` | str | fold in which this shot was **held out** |
| `model` | str | `logreg`, `lgbm` (C adds `statsbomb`, `constant`) |
| `feature_set` | str | `T0`, `T1`, `T2`, `TR` (`-` for baselines) |
| `calibration` | str | `none`, `platt`, `isotonic` |
| `p` | float64 | strictly in (0, 1) |
| `is_goal` | bool | |

Every prediction is **out of competition**: produced by a model (and calibrator) that never
saw the shot's fold. Non-penalty dev shots only.

### 6.4 Headline metric

"Pooled LOCO Brier" = mean squared error of `p` vs `is_goal` over all held-out non-penalty
dev shots (one prediction per shot, from its held-out fold). B uses it to tune; C reports it
with match-bootstrap CIs.

## 7. Geometry conventions (everyone computes these identically)

- Coordinates: kloppy StatsBomb frame, yards. Pitch 120 × 80. Every shot attacks towards
  **x = 120**. Goal centre **(120, 40)**, posts **(120, 36)** and **(120, 44)**.
- Five dev shots have x above 119.95 (up to 120.45, from kloppy's half-cell shift). Clip
  `x` to at most `119.95` before computing distance and angle.
- `distance = hypot(120 - x, 40 - y)`
- `angle` (visible goal-mouth angle, radians) `= abs(atan2(44 - y, 120 - x) - atan2(36 - y, 120 - x))`
- Hand-checked values: shot at (108, 40) → distance 12, angle 0.6435; shot at (114, 30) →
  distance 11.662, angle 0.3805.
- Mirroring: `y → 80 - y` with left and right foot swapped should give the same xG
  (proposal sanity check). Features should be mirror-invariant where that makes sense:
  use `abs(y - 40)` rather than signed offsets unless foot side is part of the feature.

## 8. Rules for every person and agent

1. **Never look at the locked test set.** Don't call any loader with `final=True`. Only
   pipeline *builders* (`build.py`, A's feature builder) may read files under
   `data/locked/`, and only to transform them into other files under `data/locked/`. No
   statistics, prints, plots or row inspection: printing a row count is the limit. Analysis,
   tuning, evaluation and report code never reads `data/locked/`. The final test is run
   once, by the whole team, after the models are frozen (Nov 30).
2. **No post-shot information** in any feature: no `is_goal`, `statsbomb_xg`, end location,
   outcome, or anything from another shot. `competition_id`/`season_id`/`match_id`/team/player
   ids are never model inputs.
3. **`shots.py` is frozen.** Changing it invalidates the cache and the leakage tests'
   guarantees. If you need a new raw field, open an issue and agree as a team first.
4. **Fit everything on training competitions only**: scalers, encoders, calibrators,
   imputation values, the penalty rate inside a fold, and hyperparameters.
5. **Reproducible:** fixed seeds, `python -m openxg <cmd>` rebuilds every number, outputs
   are deterministic (same bytes on rerun where feasible).
6. **Decide before looking.** Feature definitions (radii, sectors, thresholds) and the T3
   spec are fixed and committed *before* models are scored on them. Never tweak a feature
   because a LOCO score went up without recording it as a new, separately named variant.
7. Small PRs into `main`, each with passing tests and a short description of what changed
   and why. Another team member reviews every PR.
8. Write code that matches the existing style: small modules, docstrings that explain *why*,
   pandas, type hints, no notebooks in `src/`.

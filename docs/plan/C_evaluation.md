# Brief C: evaluation harness (Austin, branch `c/evaluation`)

**Read `docs/plan/00_shared_context.md` first.** It defines the data, the folds you must
produce (§6.2), the predictions file you consume (§6.3), the headline metric (§6.4) and the
rules (§8). This brief says what to build and how we know it's done.

## Goal

Build the model-agnostic evaluation harness the proposal describes:
- leave-one-competition-out folds
- Brier (main score), log-loss and AUC, with confidence intervals from resampling whole matches
- calibration overall (predicted vs actual goals per competition), across the range of
  predictions (reliability diagrams), and within subgroups
- paired comparisons on the same shots
- scoring of StatsBomb's own xG as a reference

At the end of week 4, generate the internal check-in report from B's predictions.

## Files you own

`src/openxg/evaluation.py` (folds + metrics), `src/openxg/calibration_eval.py`,
`src/openxg/plots.py`, `src/openxg/report.py`, `tests/test_evaluation.py`,
`tests/test_folds.py`, `docs/evaluation.md`, everything under `reports/eval/`. Shared files
(`config.py`, `__main__.py`, `pyproject.toml`) are append-only, in your own block. Pins:
`scikit-learn==1.8.0`, `matplotlib==3.10.9`.

## You are not blocked

You can build and test everything on `statsbomb_xg` and simple baselines before B produces
a single prediction. Treat them as just more rows of the §6.3 predictions format.

## What to build

### Folds (M1, merge first: B depends on it)

- `loco_folds(shots)` and `SMALL_FOLD_MAX_SHOTS = 500`, exactly as in contract §6.2.
  Compute the small-competition pool from the data, not hard-coded. At `DATA_VERSION` it
  must come out as {35, 44, 81, 87, 116, 1470}, giving 17 folds.
- Also a variant that drops single-team seasons, joined from `matches.single_team_season`.
  The proposal promises the main results again without them.

### Baselines (as prediction rows)

- `constant`: for each fold, the non-penalty conversion rate of the training competitions.
- `statsbomb`, `calibration="none"`: `statsbomb_xg` as shipped.
- `statsbomb`, `calibration="platt"`: Platt scaling of `statsbomb_xg`, fitted per fold on
  training competitions only. This separates "overall scoring rate" from "ranking", as the
  proposal says.
- Reference, not a model: `oracle_rate`, each competition's own conversion rate. Use it
  only as the denominator of a Brier skill score per competition:
  `BSS = 1 - Brier / Brier_oracle_rate`. The proposal compares each competition with this
  baseline because some competitions simply score more.

### Metrics (`evaluation.py`)

- `brier`, `log_loss` (clip p to [1e-6, 1 - 1e-6]), `auc`, BSS as above.
- `calibration_in_the_large`: Σp, Σgoals, `ratio = Σp / Σgoals`, per competition and pooled.
  The proposal target is |ratio − 1| ≤ 5% on unseen competitions. Report a pass/fail flag
  per competition and how many pass.
- `calibration_slope_intercept`: logistic regression of `is_goal` on `logit(p)`. A perfectly
  calibrated model has slope 1 and intercept 0.
- `reliability_table`: 10 equal-width bins on [0, 1], plus a quantile-bin version. Columns:
  mean p, observed rate, count, Wilson 95% interval. Also ECE.
- **Bootstrap**: resample **matches** (not shots) with replacement, B = 1000, fixed seed,
  percentile 95% CIs. `paired_difference(model_a, model_b)` uses the same resampled matches
  for both models and must reject comparisons on different shot sets (check that the
  `shot_id` sets are equal).
- **Subgroups**: headers (`body_part == "Head"`), gender, shooter position group (map
  StatsBomb `position` to FW / MF / DF; the proposal cites strong-finisher bias here),
  set pieces (`shot_type == "Free Kick"` and `play_pattern` from corner/free kick), rebounds,
  single-team vs other seasons. Calibration-in-the-large and Brier per subgroup, with CIs.

### Commands and outputs

- `python -m openxg evaluate [--exclude-single-team]`: reads `predictions_dev.parquet` if
  it exists, adds the baselines, and writes to `reports/eval/`:
  - `metrics_pooled.csv`: one row per (model, feature_set, calibration); Brier, log-loss,
    AUC with CIs; calibration ratio; slope and intercept
  - `metrics_by_competition.csv`: per fold/competition, with BSS and the 5% flag
  - `calibration_by_competition.csv`
  - `subgroups.csv`
  - `paired_vs_reference.csv`: each config vs `logreg/T0/none` and vs `statsbomb/-/none`
  - `reliability/{model}_{set}_{calibration}.png`, plus one overview figure for the best
    config per model
- `python -m openxg report --checkin` → `reports/checkin_week4.md`, generated from those
  CSVs. It should cover:
  - the best config per model on pooled LOCO Brier
  - whether calibration (Platt/isotonic) helps
  - how many competitions meet the 5% target
  - the worst-calibrated competitions and subgroups
  - how we compare with `statsbomb_xg`
  - open issues

  Keep it to facts from the tables. Wording that interprets the results is for the team to
  add.
- `docs/evaluation.md`: definitions of every metric, the fold scheme, the bootstrap, and
  the subgroup mapping.
- Stretch (sanity checks are planned for the week of Nov 16, so only if time allows):
  model-agnostic `sanity.py` taking a `predict(features_df) -> p` callable. It should check
  mirrored shots (`y → 80 - y`, feet swapped) get about the same xG, plus tight-angle and
  long-range grids.

## Success criteria (done means all of these are true)

1. **Folds (test)**: on the dev shots, `loco_folds` returns 17 folds named per §6.2. Every
   non-penalty dev shot is in exactly one test fold, no competition is in both train and
   test of a fold, the `"small"` fold is exactly {35, 44, 81, 87, 116, 1470}, and no
   `final_test.csv` match id appears anywhere.
2. **Metric correctness (tests)**: Brier and log-loss match `sklearn.metrics` on random
   data. Brier is 0 for perfect predictions. AUC is 0.5 for constant predictions.
   Calibration ratio is exactly 1 when p equals the observed rate in each group. Slope and
   intercept recover (1, 0) on data simulated from a calibrated model and (≈2, ·) when the
   logits are halved.
3. **Bootstrap (tests)**: resampling is by match. A synthetic test with strongly correlated
   shots within a match gives wider CIs than shot-level resampling. Paired differences
   raise an error when shot sets differ. Results are identical across runs with the same
   seed.
4. `python -m openxg evaluate` runs from `main` + your branch with **no** predictions file
   (baselines + StatsBomb only) and, once B's file exists, with all 24 configs. It writes
   every file listed above.
5. The StatsBomb rows exist in both versions (as shipped and Platt-recalibrated per fold on
   training competitions only), on exactly the same shots as our models (test on shot ids).
6. `--exclude-single-team` reruns everything without single-team seasons and writes to
   `reports/eval/no_single_team/`.
7. Reliability plots show the bin counts, the diagonal and Wilson intervals, and render
   without a display (matplotlib `Agg` backend).
8. `reports/checkin_week4.md` is generated, not hand-written: rerunning the command
   recreates it byte for byte from the same CSVs.
9. The harness never reads `data/locked/` and never calls a loader with `final=True`. A
   test greps `src/openxg/evaluation.py`, `calibration_eval.py` and `report.py` for
   `final=True` and `locked`.
10. All tests pass. Merged as small PRs: M1 = folds + metrics + bootstrap + StatsBomb and
    constant baselines, M2 = calibration tables + reliability + subgroups + paired
    comparisons, M3 = the check-in report on B's predictions.

## Out of scope for you

Training our models or calibrators (B), features (A), the full StatsBomb comparison write-up
(week of Nov 16), the team-xG stability check (week of Nov 23), and the final test (team,
Nov 30).

# Brief B: models and calibration (Avery, branch `b/models`)

**Read `docs/plan/00_shared_context.md` first.** It defines the data, the feature table you
consume (§6.1), the folds (§6.2), the predictions file you must produce (§6.3) and the
rules (§8). This brief says what to build and how we know it's done.

## Goal

Train a logistic regression (interpretable baseline) and a LightGBM model (main model) on
each feature set T0, T1, T2 and TR, with equal tuning effort and cross-validation that holds
out whole competitions. Then calibrate them (none / Platt / isotonic, fitted only on
training competitions). Write out-of-competition predictions for every non-penalty dev
shot, and save the fitted models.

## Files you own

`src/openxg/models.py`, `src/openxg/calibration.py`, `src/openxg/train.py`,
`tests/test_models.py`, `tests/test_calibration.py`, `docs/models.md`. Shared files
(`config.py`, `__main__.py`, `pyproject.toml`) are append-only, in your own block. Pins:
`scikit-learn==1.8.0`, `lightgbm==4.6.0`.

## Getting unblocked

- **Features**: until A's M1 merges, compute T0 yourself from §7 of the shared context
  (`distance`, `angle`, `x`, `abs_y_offset`, `is_female`). Write the code so it reads
  `features_dev.parquet` + `FEATURE_SETS` the moment they exist. Never hard-code a column
  list that duplicates `FEATURE_SETS`.
- **Folds**: until C's M1 merges, use `LeaveOneGroupOut` with groups = `competition_id`,
  with the six tiny competitions mapped to `"small"` (§6.2). Switch to
  `openxg.evaluation.loco_folds` once it lands; the folds must be identical.

## What to build

### Models (`models.py`)

- One interface for both: `make_model(kind: "logreg" | "lgbm", feature_set: str,
  params: dict | None) -> model` with `fit(X, y)` and `predict_proba(X) -> np.ndarray` of
  P(goal), clipped to [1e-6, 1 - 1e-6].
- **Logistic regression**: sklearn pipeline. Standardise numerics; one-hot categoricals with
  `handle_unknown="ignore"` (unseen categories show up in held-out competitions); L2
  penalty, tune `C`. You may add a few fixed transforms that apply to every set (e.g.
  `log(distance)`, `distance * angle`). Document them; never choose them per fold.
- **LightGBM**: `objective="binary"`, native categoricals (convert the string columns to
  pandas `category` with categories fixed from the training fold). Set `deterministic=True`,
  `force_row_wise=True`, a fixed `seed`, and a fixed `num_threads` so reruns match.
  **Monotone constraints**: `distance` −1 (xG can't rise as the shot moves away),
  `angle` +1. No early stopping on the held-out competition. If you want early stopping,
  use an inner split of the training competitions only.
- Penalties: not modelled. `PENALTY_RATE` is the conversion rate of penalties in the
  training data (within a LOCO fold, training competitions only; for the final models, all
  dev = 0.767). Predicting for a penalty returns that constant.

### Tuning

- **Equal effort**: the same budget for both models, e.g. 25 random configs per
  (model, feature set) drawn from fixed search spaces with a fixed seed, scored on the same
  folds. Selection metric: pooled LOCO Brier (§6.4). Log every config and score to
  `reports/tuning/{model}_{set}.csv`.
- Cost guard: LightGBM on ~90k rows × 17 folds × 25 configs × 4 sets is a lot. Parallelise
  with joblib. If it's still too slow, cut configs **for both models equally** or tune on 5
  grouped folds; document what you chose in `docs/models.md`.
- Be honest in the docs: hyperparameters are picked on the same LOCO folds we report, so
  LOCO scores are slightly optimistic. The locked final test is the unbiased check. Do not
  run it.

### Calibration (`calibration.py`)

- Methods: `none`, `platt` (logistic regression on `logit(p)`), `isotonic`
  (`IsotonicRegression(out_of_bounds="clip")`, output clipped to [1e-6, 1 - 1e-6]).
- **Fit only on training competitions.** For each outer LOCO fold:
  1. On the training competitions, get out-of-fold base predictions with an inner grouped
     split (e.g. `GroupKFold(5)` over the fold groups).
  2. Fit the calibrator on those inner out-of-fold predictions.
  3. Fit the base model on all training competitions.
  4. Predict the held-out fold, then apply the calibrator.
- The final released models repeat this on all dev data: calibrator on inner out-of-fold
  predictions over all dev folds, base model on all dev.

### Outputs (`train.py`, `python -m openxg train`)

- `data/processed/predictions_dev.parquet` in **exactly** the contract §6.3 format:
  2 models × 4 sets × 3 calibrations = **24 configs × 95,677 rows**.
- `data/models/{model}_{set}_{calibration}.joblib` (fitted on all dev) +
  `data/models/{model}_{set}_{calibration}.json` with: features, categorical levels,
  params, penalty rate, `DATA_VERSION`, git commit, library versions, training row count.
- `docs/models.md`: model choices, search spaces, the chosen params, the calibration
  procedure, and any deviation from this brief.
- Stretch (only if everything above is done): `openxg.predict.predict_shot(shot: dict,
  freeze_frame: list[dict], model="lgbm", feature_set="T2") -> float`, using A's
  `build_features`. EC1 needs it by Nov 30, not now.

## Success criteria (done means all of these are true)

1. `python -m openxg train` runs end to end from `main` + your branch and writes
   `predictions_dev.parquet` with 24 configs. Each config has exactly one prediction per
   non-penalty dev shot (95,677). `p` is strictly in (0, 1) and there's no NaN (test).
2. **Out-of-competition guarantee (test)**: for every row, the base model and the
   calibrator that produced it were fitted on data containing no shot from that row's
   `fold`. Implement it as a test on a small synthetic or fixture dataset that records the
   training shot ids.
3. Calibrators never see held-out data. The same test also asserts the calibrator's
   training shot ids ∩ held-out shot ids = ∅ and the calibrator's training shots ⊆ the
   outer training competitions.
4. **Monotonicity (test)**: for each fitted LightGBM model, raising `distance` with all
   other features fixed never raises `p`, checked on ≥ 1,000 dev rows over a distance grid.
   Also report (not assert) a ray check: shots moved straight away from the goal centre
   (distance, angle, x and y all updated) should have non-increasing xG in ≥ 99% of cases.
5. **Equal tuning effort**: the tuning logs show the same number of configs and the same
   folds for `logreg` and `lgbm` within each feature set.
6. **Determinism**: running `train` twice gives identical `predictions_dev.parquet`
   (hash, or `DataFrame.equals` if parquet metadata differs; document which).
7. Saved models load and reproduce their predictions on 100 dev rows exactly. Metadata JSON
   has every field listed above.
8. `PENALTY_RATE` comes from training data only (test with a fold that excludes some
   penalties).
9. Sanity numbers in the PR description (pooled LOCO Brier for all 24 configs; C's harness
   gives the official numbers): every model beats a constant training-rate baseline, and
   T2 LightGBM beats T0 logistic regression. If not, explain in the PR rather than tuning
   further on the folds.
10. Unseen categories in a held-out competition don't crash either model (test).
11. All tests pass. Merged as small PRs: M2 = models + tuning + uncalibrated predictions,
    M3 = calibration + all 24 configs + saved models.

## Out of scope for you

Feature engineering (ask A for changes), evaluation tables and plots (C), the StatsBomb
comparison (C), and the locked final test (team, Nov 30).

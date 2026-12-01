# OpenXG v1.0: pre-registered design

This file fixes every modelling and evaluation choice **before any model is scored**. The
commit that adds it comes before the first `python -m openxg train` run, and the git history
is the evidence. It replaces the weeks 2–4 briefs in `docs/plan/` wherever they disagree, and
it answers the six questions from the proposal feedback (summarised in
`docs/feedback_response.md`). Feature definitions are in `docs/features.md`, which is part
of this pre-registration.

Changes after the first model is scored go in the **Amendments** log at the end, with a
date and a reason. A change made after seeing results is a new, separately named variant,
never an edit of the original.

## 1. Data and splits (unchanged from week 1)

- StatsBomb open data at commit `4b73468` (`DATA_VERSION`), parsed with kloppy 3.19.1.
- Locked final test: AFCON 2023, Euro 2024, Copa América 2024 and Women's Euro 2025
  (166 matches, `splits/final_test.csv`). It is read only by the table builders and by
  `final.py`, and it is scored once, by the team, after the models are frozen.
- Dev: 3,795 matches; 95,677 non-penalty shots (9,879 goals); 1,060 penalties.
- Modelled shots: every non-penalty shot outside shoot-outs. Penalties get one fixed rate,
  their conversion in the training data (0.767 on all dev).

## 2. Feature sets

| Set | Information | Used for |
|---|---|---|
| T0 | shot location as distance and angle; gender | any shot |
| T1 | T0 + StatsBomb annotations (body part, technique, shot type, play pattern, first time, under pressure, assist, rebound, score) | annotated shots |
| T2 | T1 + positions from the shot's event freeze frame (keeper, players between ball and goal, pressure, open goal) | all open-data shots |
| TR | T0 + the position features of T2 | our own tracking (P1/P2-b) |
| T3 | T2 + 360 features (camera-view-aware counts; defence at the final pass) | shots with 360 data |

Two changes from the proposal and the briefs, both decided before any scoring:

1. **T0 drops `x` and `|y − 40|`.** Up to mirroring, they are a function of distance and
   angle, so no information is lost. Without them, location enters LightGBM only through
   distance and angle, which is what makes the monotone constraints meaningful (§4.3).
2. **Every feature is mirror-invariant by construction.** Under `y → 80 − y` with the feet
   swapped, the inputs stay the same, so xG does too. Body part becomes {Foot, Head, Other}
   plus `inverted_foot`. The eight pressure sectors (after Gu et al.) are folded into five
   left/right-symmetric groups. The proposal's mirrored-shot check then becomes an exact
   end-to-end test of the code.

`competition_id`, `season_id`, `match_id`, team and player ids are never model inputs.
No feature uses anything recorded after the shot, nor any other shot.

## 3. Primary models

Pre-registered before scoring:

- **LightGBM-T2**: the primary model for open data.
- **LightGBM-TR**: the primary model for the lab's tracking pipeline (P2-b).
- **Logistic regression on T0**: the reference baseline.

The other combinations are reported but are not primary.

## 4. Models and tuning

### 4.1 Logistic regression

- Inputs: numeric and boolean features, plus two fixed extra terms whenever distance and
  angle are present, `log_distance = log(distance)` and `distance_x_angle`. These are the
  same for every set and never chosen per fold.
- Numeric columns are standardised; categoricals are one-hot encoded with
  `handle_unknown="ignore"`; L2 penalty; lbfgs; `max_iter=5000`.
- Search space: `C = 10^u`, `u ~ Uniform(−4, 2)`.

### 4.2 LightGBM

- `objective="binary"`, native categoricals (levels fixed from the training data; unseen
  levels become missing), `deterministic=True`, `force_row_wise=True`, `num_threads=1`,
  `seed=5118`, `verbose=-1`.
- Search space:

| parameter | distribution |
|---|---|
| `num_leaves` | choice {7, 15, 31, 63} |
| `learning_rate` | log-uniform [0.01, 0.1] |
| `n_estimators` | integer log-uniform [100, 1000] |
| `min_child_samples` | choice {20, 50, 100, 200, 400} |
| `reg_lambda` | log-uniform [1e-3, 10] |
| `colsample_bytree` | uniform [0.5, 1.0] |
| `subsample` | uniform [0.6, 1.0], with `subsample_freq=1` |

### 4.3 Monotonicity (feedback F3)

- LightGBM constrains **both** `distance` (−1) and `angle` (+1), with
  `monotone_constraints_method="intermediate"`.
- Along any straight line leading away from the goal centre, distance rises and the visible
  angle falls. The angle falls because the goal centre lies inside every circle through
  both posts, so the line leaves each circle of constant angle exactly once.
- Since location enters only through these two features, the two constraints together
  guarantee that **xG never rises as a shot moves straight away from goal**.
  - For T0 this holds exactly.
  - For T1, T2 and TR it holds with the other features held fixed. For T2, a ray check
    that recomputes every feature is reported but not asserted (§8).
- A unit test checks the constraint on a grid of at least 1,000 dev rows.
- **Ablation:** an unconstrained LightGBM (`lgbm_free`) gets the same search space, seed,
  folds and budget for all four sets. It is compared with the constrained model on:
  - the paired Brier and log-loss differences;
  - per-competition calibration intercept and slope (meta-analysed, §5.2);
  - calibration in the two regions where the constraint binds: distance > 25 yd and
    angle < 0.2 rad.
- The released models stay constrained regardless. If the unconstrained model is
  significantly better (the CI of the Brier difference lies below 0), we report that cost.
- The angle constraint also guards against the tight-angle labelling bias that Davis et al.
  found, where tight-angle attempts were recorded as shots mostly when they scored or were
  saved.

### 4.4 Nested leave-one-competition-out (LOCO) tuning and calibration

**Outer folds.** One fold per dev `competition_id`, with all its seasons pooled.
Competitions with fewer than 500 non-penalty dev shots are pooled into one `"small"` fold.
That gives 17 folds at `DATA_VERSION`.

**Budget.** 25 configurations per model, drawn once from the search space with seed 5118.
The same 25 are used in every fold, and the number is the same for both models (equal
tuning effort).

**Inside each outer fold**, for each model and feature set:

1. On the outer-training competitions, run `GroupKFold(5)` grouped by `competition_id` to
   get inner out-of-fold predictions for every configuration.
2. Select the configuration with the lowest pooled inner out-of-fold Brier. Ties go to the
   lower index.
3. Fit the calibrators on that configuration's inner out-of-fold predictions:
   - `none`;
   - `platt`: a logistic regression of the label on `logit(p)`, with intercept and slope;
   - `isotonic`: `IsotonicRegression(out_of_bounds="clip")`, increasing.

   All outputs are clipped to [1e-6, 1 − 1e-6].
4. Refit the selected configuration on all outer-training shots, predict the held-out
   competition, and apply each calibrator.

**Consequences.** No model, calibrator, encoder, scaler or hyperparameter ever sees the
held-out competition, so LOCO scores carry no tuning optimism. The penalty rate is also
taken from the training competitions only.

**Released models** repeat steps 1–4 with all dev data as the training set (`GroupKFold(5)`
over all 22 dev competitions).

**Released calibration.** For each model and feature set, let `best` be the method with the
lowest pooled LOCO Brier. Going in the order none → Platt → isotonic, release the first
method whose paired match-bootstrap 95% CI for (Brier − Brier of `best`) includes 0.

## 5. Evaluation

### 5.1 Headline metric (feedback F6)

Per held-out competition, with every prediction out of competition:

- **Calibration intercept α:** the intercept of a logistic regression of `is_goal` with
  `logit(p)` as a fixed offset, i.e. the slope is fixed at 1. α = 0 means the overall level
  is right.
- **Calibration slope β:** the slope of a logistic regression of `is_goal` on `logit(p)`
  with a free intercept. β = 1 is ideal; β < 1 means predictions are too extreme, β > 1 too
  timid.

These replace the proposal's 5% target on aggregate predicted vs actual goals. An intercept
shift alone meets that target, while α and β also catch spread errors. The ratio of
predicted to actual goals is still reported, but only as a description.

### 5.2 Summarising across competitions

- Per-competition α and β get percentile CIs from a match bootstrap within the competition
  (B = 500). Their bootstrap SDs serve as standard errors.
- Random-effects meta-analysis (DerSimonian–Laird) over the k folds gives:
  - the pooled mean, its 95% CI, and the between-competition variance τ²;
  - a **95% prediction interval for a new competition**:
    `mean ± t(k−2, 0.975) × sqrt(τ² + SE(mean)²)`.
- **Targets:** pooled α in [−0.1, 0.1] and pooled β in [0.9, 1.1], for the primary models
  and their released calibration. We also report how many competitions have CIs that
  exclude α = 0 or β = 1.
- If a target is missed, we explain why rather than tune on the folds or the test set.

### 5.3 Secondary metrics

- **Pooled over held-out shots:** Brier (the main accuracy score), log-loss (p clipped to
  [1e-6, 1 − 1e-6]) and AUC. Their 95% CIs come from a match bootstrap stratified by
  competition (B = 1000, seed 5118).
- **Per competition:**
  - Brier skill score against that competition's own conversion rate,
    `1 − Brier / Brier(rate)`;
  - the ratio of predicted to actual goals;
  - ECE over 10 equal-width bins;
  - reliability tables over 10 equal-width bins and 10 quantile bins, with Wilson
    intervals.
- **Paired comparisons** reuse the same bootstrap resamples for both models and refuse to
  compare models scored on different shots.
- **Baselines** are reported as rows in the same tables:
  - `constant`: the training-fold conversion rate;
  - `statsbomb/none`: `statsbomb_xg` as shipped;
  - `statsbomb/platt`: Platt scaling of `statsbomb_xg`, fitted per fold on the training
    competitions.

  Comparing the two StatsBomb rows separates the overall scoring level from the ranking.

### 5.4 Subgroups

Calibration and accuracy within subgroups (α, β, Brier and the predicted/actual ratio,
with CIs), pooled across held-out competitions:

- headers
- women's matches
- shooter position group: FW / MF / DF (strong finishers bias xG, Davis & Robberechts)
- direct free kicks; shots from corners; shots from indirect free kicks
- rebounds
- single-team seasons vs the rest
- long range (distance > 25 yd)
- tight angle (angle < 0.2 rad)

### 5.5 Single-team seasons

- All evaluation tables are repeated on the shots outside single-team seasons
  (`reports/eval/no_single_team/`).
- LightGBM-T2 is also retrained without single-team seasons (same nested procedure) and
  scored on the same shots, to test whether great finishers in training bias it.

## 6. The 360 study (EC3; feedback F1)

**Coverage**, from match metadata:

- AFCON 2023 has 360 data for 1 of 52 matches and Copa América 2024 for 0 of 32.
- Euro 2024 (51/51) and Women's Euro 2025 (31/31) are fully covered.

**Training and LOCO data (dev).** Non-penalty shots that have a 360 frame for the shot
event, in the 343 dev matches with 360 data across 8 competitions:

- Ligue 1 2021/22 and 2022/23 (58 matches)
- Bundesliga 2023/24 (34)
- La Liga 2020/21 (35)
- MLS 2023 (6)
- FIFA World Cup 2022 (64)
- Women's Euro 2022 (31)
- Euro 2020 (51)
- Women's World Cup 2023 (64)

133 of these matches belong to single-team seasons (PSG, Leverkusen, Barcelona, Inter
Miami).

**Folds.** LOCO over these competitions, with the same rule of pooling competitions under
500 shots into `"small"`.

**Final test.** Euro 2024 and Women's Euro 2025, the shots with a 360 shot frame (82
matches). The single AFCON 360 match is excluded because one match out of 52 is not
representative; Copa América has none.

**Comparison.** T2 and T3 are trained on the **same** 360 dev shots with the same nested
tuning budget (§4.4), for both models, and scored on the same held-out shots.

- **Primary estimand:** LightGBM, Platt-calibrated. Recalibration fixes the overall level,
  so the focus is on accuracy and subgroup calibration. It is measured as:
  - the paired differences T3 − T2 in Brier and log-loss, with match-bootstrap CIs;
  - the meta-analysed α and β of each model;
  - subgroup calibration (headers, women's matches, set pieces).
- **Context only:** LightGBM-T2 trained on all dev data, on the same shots.
- **Repeat:** the comparison is repeated on the shots outside single-team seasons (the 210
  international-tournament matches).

Every result is reported, whatever it shows. Even no improvement tells the lab whether 360
data is worth collecting for xG.

## 7. TR robustness (feedback F2, F5): planned, no longer optional

### 7.1 Assumption

TR is xG **given a detected shot**: the shot time and the shooter's location are inputs,
which in the lab pipeline P2-b supplies. All TR scores on StatsBomb data assume perfect
detection. Detection errors enter as follows.

### 7.2 Position noise and occlusion

These use the per-fold models from §4.4 with each model's released calibration, applied to
the held-out fold only:

| condition | levels |
|---|---|
| clean | — |
| Gaussian noise on the shot location and on every freeze-frame player | σ ∈ {0.5, 1, 2, 3} yd |
| each non-keeper player dropped independently | q ∈ {0.1, 0.25, 0.5} |
| the opposing keeper dropped | q ∈ {0.1, 0.25, 0.5} |
| real camera masks (360 shots only): freeze-frame players outside the 360 visible area dropped | — |
| real broadcast frames (360 shots only): TR inputs rebuilt from the 360 shot frame (camera-limited, positions from video) | — |

- **Seeds:** 5 per random condition.
- **Reference:** T0 receives the same shot-location noise and is the reference line. T0
  needs only the shot location, so it is unaffected by the dropout conditions.
- **Noise-trained variant:** for σ ∈ {1, 2}, each fold's TR model is retrained, with its
  selected configuration and the same calibration procedure, on training data carrying the
  same noise. It is then scored on noisy test data.
- **Timing error:** read through the noise scale. A frame Δt seconds off moves players by
  about v·Δt, with v from 2 to 7 m/s.
- **Metrics:** pooled Brier, log-loss and AUC; meta-analysed α and β.
- **Criterion:** the largest σ (and q) at which TR still beats T0 on pooled Brier under the
  same condition, and at which its pooled slope stays in [0.9, 1.1].

### 7.3 Missed and spurious detections

These do not change any single xG value; they change the totals that later projects sum.
On clean held-out predictions from LightGBM-TR, we simulate team-match totals:

- **recall** r ∈ {0.95, 0.9, 0.8}, with misses either
  - at random, or
  - concentrated on low-xG shots: miss probability ∝ (1 − percentile rank of p), scaled to
    a mean of 1 − r;
- **precision** π ∈ {1, 0.95, 0.9}: false positives per team-match ~ Poisson(detected
  shots × (1 − π)/π), each with an xG drawn from the lowest-xG quartile of the held-out
  predictions. This is an assumption.

With 200 replicates (seed 5118), we report the bias, RMSE and relative bias of team-match
totals against perfect detection, next to the natural spread of goals around xG.

## 8. Sanity checks and other analyses

- **Mirror:** features recomputed on mirrored shots and freeze frames give identical
  predictions for every released model on every dev shot (max |Δp| ≤ 1e-12).
- **xG surfaces:** heatmaps for the T0 models.
- **Tight angles and long range:** observed rate vs our mean LOCO prediction vs StatsBomb,
  with Wilson intervals, for angle < 0.2 rad and distance > 30 yd.
- **Ray check (reported, not asserted):** move each dev shot 2 yd straight away from the
  goal centre with its freeze frame unchanged, recompute the features, and report the share
  of shots whose LightGBM-T2 xG does not rise.
- **Team-xG stability (Davis et al., "a good model is not a useful metric"):**
  - Seasons: multi-team seasons only; team-seasons need at least 10 matches.
  - Split each team-season's matches by date into first and last ⌊n/2⌋.
  - Compare the correlation between halves for non-penalty xG for, against and difference
    with the same correlation for goals.
  - Compare how well first-half xG difference predicts second-half goal difference with
    how well first-half goal difference does.
  - xG comes from the LOCO predictions of LightGBM-T2 (released calibration), with
    StatsBomb as reference. CIs come from resampling team-seasons (B = 2000).
- **Prediction speed:** `predict_shot` latency (median and p95 over 1,000 warm calls) and
  batch throughput, per released model.

## 9. Committed minimum (feedback F4)

If time runs short, items are dropped in reverse order:

1. **Must ship:** LR and LightGBM on T0, T2 and TR; calibration none and Platt; LOCO
   evaluation with α and β per competition (meta-analysed) plus Brier with CIs; the
   StatsBomb comparison; a frozen release with `predict_shot`; the guarded final test.
2. **Planned:** T1; isotonic; subgroups; the monotonicity ablation; sanity checks; TR
   robustness (§7).
3. **Stretch, committed to be reported whatever the result:** the 360 study (§6);
   team-xG stability; retraining without single-team seasons.

## 10. Final test protocol

1. `python -m openxg freeze` writes `src/openxg/weights/FROZEN.json` (the SHA-256 of every
   weight file, plus the git commit), and the team commits it.
2. `python -m openxg final-test --confirm` refuses to run:
   - without a matching freeze manifest;
   - on a dirty git tree;
   - a second time, unless given `--rerun-reason`, which is logged in
     `reports/final/RERUNS.md`.
3. It scores:
   - every frozen configuration and the baselines, with the §5 metrics per test
     competition;
   - `statsbomb/none`, plus a Platt version fitted on all dev;
   - the §6 360 comparison on the Euro 2024 and Women's Euro 2025 360 shots.
4. It is run once, by the team, and its numbers are reported as they come.

## Amendments

1. **Nov 20, before any T3 model was trained.**
   - **Unreadable file.** At `DATA_VERSION`, the 360 file for dev match 3845506 (Women's
     Euro 2022, England–Sweden) is truncated JSON in the source repository itself; git
     reports a clean checkout. This match is left out of the 360 study, which leaves 342
     of the 343 dev 360 matches. The match stays in every non-360 analysis. The list is
     written to `reports/threesixty_unreadable.csv`.
   - **Coordinate check.** kloppy 3.19.1's full 360 loader crashes on these files. So the
     coordinate test applies kloppy's own `parse_coordinates` helper at the fidelity
     kloppy detects, instead of calling the loader.
   - **Fidelity.** Shot and pass/carry fidelity agree in all 426 matches with 360 data, so
     the shot-based shift equals kloppy's.
2. **Nov 20, after the first full dev run and before any final-test data were used.**
   - **What failed.** The pre-registered mirror check (§8: max |Δp| ≤ 1e-12) failed for the
     LightGBM models.
     - LightGBM-T2 differed for 0.31% of dev shots (0.12% by more than 0.001; max 0.018;
       mean 4e-6). LightGBM-TR differed for 0.20%, and T0 for fewer than 0.01%.
     - Logistic regression on T0 and T1 agreed to 1e-13.
   - **Why.**
     - The features are mirror-symmetric mathematically, but y and 80 − y are not exact
       mirrors in binary floating point, so mirrored features agreed only to ≤ 1.4e-14.
     - LightGBM placed thresholds between training values one rounding unit apart, so that
       noise flipped branches.
     - Separately, `n_opp_within_5` flipped for 8 shots with a defender at exactly 5 yd.
   - **Fix.** This is a software fix forced by a pre-registered correctness check; it was
     not chosen for any performance score.
     - Every float feature is rounded to 6 decimals.
     - Distances and angles are snapped to 9 decimals before thresholds.
     - Pressure groups are computed from the absolute angle, which is symmetric on sector
       boundaries.
   - **Size of the change.** Continuous features move by at most 5e-7. `n_opp_within_5`
     changes by 1 for 32 dev shots, where a defender at exactly 5 yd is now counted, as the
     definition says.
   - **Unchanged.** No feature, model, search space, seed or decision rule changes.
   - **Rerun and record.** The whole pipeline is rerun with `python -m openxg all` before
     freezing. The first run's outputs stay in git history (commit "First full run") for
     comparison.
   - **Also changed.** Released weight files are now written with LF line endings and
     marked `-text` in `.gitattributes`, so the freeze hashes match on every OS.
3. **Nov 29, before the first push to GitHub.**
   - **What changed.** The development commits were regrouped into one sequence of commits
     per team member, following the group work division in the proposal (Section 5):
     - A: data, features, and the 360 and robustness studies;
     - B: models, calibration and the release;
     - C: this evaluation protocol, the metrics and the checks.
   - **What the regrouped history does and doesn't show.** It keeps this file ahead of every
     model and result, but all its commits are dated Nov 29.
   - **Where the original history is.** The original timestamped history is preserved on the
     branch `openxg-v1` and can be shared on request. In it, this file was committed at
     17:21 on Nov 20 and the first training run started at 17:25. The "First full run"
     commit cited in Amendment 2 belongs to that history.
   - **Unchanged.** No code, data or result changed, and the final tree is identical to the
     tip of `openxg-v1`.

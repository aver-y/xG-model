# OpenXG: response to the proposal feedback

COMP 5118, sub-project P2-a. Jonah Pasquantonio, Avery Zeng, Austin Thambipillai.

Thank you for the six questions. Each one changed the design. Development results, all out of
competition, are summarised in `reports/model_card.md`. All the changes are recorded in
`docs/preregistration.md`, which was committed before any model was scored, so the git
history shows that the decisions came first.

## 1. Which competitions test the 360 study, and what is left for T3 training?

You are right that the original test set barely supports a 360 study. From the match
metadata:

| | matches | with 360 data |
|---|---|---|
| AFCON 2023 (test) | 52 | 1 |
| Copa América 2024 (test) | 32 | 0 |
| Euro 2024 (test) | 51 | 51 |
| Women's Euro 2025 (test) | 31 | 31 |

- **T3 test set:** Euro 2024 and Women's Euro 2025, which are the competitions with full
  coverage (82 matches). The single AFCON match is left out because one match in 52 is not
  representative. This also gives one men's and one women's tournament.
- **T3 training data:** the 360 dev matches.
  - There are 343 such matches across 8 competitions: Ligue 1 2021/22 and 2022/23, Bundesliga
    2023/24, La Liga 2020/21, MLS 2023, World Cup 2022, Women's Euro 2022, Euro 2020 and
    Women's World Cup 2023.
  - One of these files, Women's Euro 2022 England–Sweden, is truncated JSON in StatsBomb's
    own repository, which leaves **342 matches and 8,239 shots with a 360 frame** (8,131 of
    them non-penalty, the shots the study models).
  - 133 of these matches come from single-team seasons (PSG, Leverkusen, Barcelona, Inter
    Miami). We therefore repeat every 360 result on the 210 international-tournament
    matches alone.
- **How T2 and T3 are compared:** both are trained on the **same** 360 shots with the same
  tuning budget, and evaluated with leave-one-competition-out over those 8 competitions.
  The only difference is the 360 features. The full-data T2 model is reported next to them
  for context.
- *Implemented in:* `src/openxg/threesixty.py`, `src/openxg/study360.py` and
  `reports/study360/`.

## 2. TR assumes the shot moment and shooter location are known. How does detection error enter?

Yes: TR is xG **given a detected shot**, and it takes the shot's time and location from
P2-b. We now state this assumption in the model card. Detection error enters in two
different ways.

- **Errors in a detected shot's location or timing** change TR's inputs.
  - We inject Gaussian noise on the shot location and on every player, and measure the
    damage (see question 5).
  - A frame that is Δt seconds late moves players by roughly v·Δt, so the noise scale can
    also be read as timing error. For example, 0.2 s at 5 m/s is about 1 yd.
- **Missed or spurious detections** do not change any single xG value; they change the totals
  that P4 and P6 add up.
  - We simulate them on our out-of-competition TR predictions, at recall 0.95, 0.9 and 0.8.
    Misses are either random or concentrated on low-xG shots, such as scrambles and blocked
    shots.
  - We also vary precision between 1, 0.95 and 0.9. Each false positive is given the xG of a
    low-quality shot, which is an assumption we state.
  - We report the bias and RMSE of team-match xG totals against perfect detection, next to
    the natural spread of goals around xG.
- *Implemented in:* `src/openxg/robustness.py` (`detection_error`) and
  `reports/robustness/detection_error.csv`.

## 3. Which variables carry the monotonicity constraint, and how do you check it does not hurt calibration?

- **Both distance (decreasing) and angle (increasing)**, and location enters the model only
  through these two.
  - We removed raw `x` and `|y − 40|` from T0. Up to left–right mirroring, they are a function
    of distance and angle, so no information is lost.
  - Along any straight line leading away from the goal centre, distance rises and the visible
    angle falls. So the two constraints together guarantee that xG never rises as a shot moves
    straight away from goal.
  - Constraining distance alone would not give that guarantee while `x` and `y` were still
    inputs.
- **Checks:**
  1. A unit test on 1,000 dev rows.
  2. An unconstrained LightGBM with the same search space, folds and budget. We compare the
     paired Brier and log-loss differences, per-competition calibration slope and intercept,
     and calibration in the two regions where the constraint binds: shots beyond 25 yd and
     angles under 0.2 rad.
- The released models stay constrained, and we report the cost. The angle constraint also
  guards against the tight-angle labelling bias that Davis et al. describe.
- *Implemented in:* `src/openxg/models.py` and `reports/eval/monotonicity/`.

## 4. If time runs short, what is the committed minimum?

| Priority | Contents |
|---|---|
| **Must ship** | Logistic regression and LightGBM on T0, T2 and TR; no calibration and Platt; leave-one-competition-out evaluation with per-competition calibration slope and intercept (meta-analysed) and Brier with CIs; the StatsBomb comparison; a frozen release with `predict_shot`; the one-shot final test |
| Planned | T1; isotonic calibration; subgroups; the monotonicity ablation; sanity checks; the TR robustness study |
| Stretch, reported whatever the result | The 360 study; team-xG stability; retraining without single-team seasons |

We have now built all three tiers.

## 5. Will the TR noise and occlusion test become a planned experiment?

Yes. It is now planned and pre-registered. Each held-out competition is predicted by its
own fold's model, with the inputs perturbed at test time:

- **Noise:** σ = 0.5, 1, 2 and 3 yd on the shot and on every player.
- **Occlusion:** a random 10%, 25% or 50% of players dropped, and separately the keeper
  dropped in 10%, 25% or 50% of shots.
- **Real camera masks:** players outside the 360 visible area are dropped.
- **Real broadcast frames:** TR inputs are rebuilt from the 360 frames, which have
  camera-limited views and positions taken from video.

Each random condition runs with 5 seeds. We also retrain TR on noisy data (σ = 1 and 2) to
see whether that restores calibration.

- **Criterion:** the largest noise or occlusion level at which TR still beats T0 (which
  needs only the shot location) on Brier, while its pooled calibration slope stays within
  [0.9, 1.1].
- *Implemented in:* `src/openxg/robustness.py` and `reports/robustness/`.

## 6. Replace the 5% aggregate-goals target with per-competition calibration slope and intercept?

Yes. You are right that an intercept shift alone meets an aggregate target. The headline is
now, for each held-out competition:

- the **calibration intercept**, with the slope fixed at 1;
- the **calibration slope**;

each with confidence intervals from resampling matches. A random-effects meta-analysis
across the 17 held-out folds gives the pooled mean, the between-competition variance, and a
**95% prediction interval for a new competition**, which is the quantity the lab cares
about.

- **Targets:** pooled intercept in [−0.1, 0.1] and pooled slope in [0.9, 1.1].
- The aggregate predicted/actual ratio is still reported, but only as a description.
- *Implemented in:* `src/openxg/evaluation.py` and `reports/eval/`.

## Other changes worth knowing about

- **Mirror symmetry by construction.** Body part is now Foot, Head or Other, plus a flag for
  an inverted foot (for example, a right-footed shot from the left). Pressure sectors are
  folded into left/right-symmetric groups. A mirrored shot therefore gets exactly the same
  xG, and the proposal's sanity check becomes an exact end-to-end test.
- **Nested tuning.** Hyperparameters are chosen inside each outer fold, on the training
  competitions only, and the calibrators are fitted on the inner out-of-fold predictions. The
  leave-one-competition-out scores therefore carry no tuning optimism, and the final test
  remains an untouched check.

## Revised timeline and work division

A, B and C are the authors in the order listed:

- **A (Jonah)** leads data and features: T0–T2, TR, the 360 data and T3, the 360 study, and
  the TR robustness study.
- **B (Avery)** leads models, tuning, calibration and the release: the package, the
  `predict_shot` function, the model card, the freeze and final-test tooling, and this
  response.
- **C (Austin)** leads this pre-registered evaluation protocol: the folds, the calibration
  intercept and slope, the bootstrap, the StatsBomb comparison, the sanity checks and the
  team-xG stability check.

Each of us commits our own part, and every pull request is reviewed by another member.

| Week of | Milestone | Lead |
|---|---|---|
| Nov 16 | Pre-registration answering the feedback; feature sets T0–T2, TR and T3; nested training and calibration; evaluation harness | C, A, B |
| Nov 23 | StatsBomb comparison, sanity checks and team-xG stability; 360 study; TR robustness and detection-error studies; rerun with the Amendment 2 features (done Nov 21) | C, A |
| Nov 30 | Team review; freeze the models (`python -m openxg freeze`); run the final test once, together | all (B: tooling) |
| Dec 7 | Report draft | all |
| Dec 14 | Final report and v1.0 release (due Dec 18) | all |

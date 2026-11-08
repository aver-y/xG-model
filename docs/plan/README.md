# Weeks 2–4 plan

| File | For | Use |
|---|---|---|
| `00_shared_context.md` | everyone | project, data facts, contracts between branches, rules. Read first. |
| `A_features.md` | Jonah, branch `a/features` | feature sets T0/T1/T2/TR, 360 loading, T3 spec |
| `B_models.md` | Avery, branch `b/models` | logistic regression, LightGBM, tuning, calibration, predictions |
| `C_evaluation.md` | Austin, branch `c/evaluation` | folds, metrics, bootstrap, calibration checks, StatsBomb scoring, check-in report |

To hand a brief to a coding agent working in the repo:

> You are working on the OpenXG repo on branch `<branch>`. Read
> `docs/plan/00_shared_context.md`, then `docs/plan/<X>.md`. Your job is to meet every item
> under "Success criteria" in your brief, while following the rules in §8 of the shared
> context. Stay inside the files your brief says you own; edit shared files only in your
> own block. Work in small commits and run `python -m pytest` before each one. When a
> criterion can't be met, stop and explain why instead of working around it.

Merge order: C's folds (M1) → A's T0/T1 (M1) → B's models (M2) → A's T2/TR (M2) →
B's calibration + C's check-in report (M3).

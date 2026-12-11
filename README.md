# OpenXG

An open, calibrated expected-goals model for unseen competitions (COMP 5118, CARDS P2-a).

Release v1.0 includes portable model weights (LightGBM text and JSON, no pickle).
See [model card](reports/model_card.md) for results and limitations and
[feedback response](reports/feedback_response.md) for the proposal response.

## Use a released model

```python
from openxg import predict_shot

shot = {"x": 108.0, "y": 34.0, "gender": "female", "body_part": "Left Foot",
        "technique": "Normal", "shot_type": "Open Play", "play_pattern": "Regular Play"}
predict_shot(shot, model="lgbm", feature_set="T0")
```

Coordinates are StatsBomb yards, attacking towards x = 120. T2 accepts annotated
freeze frames; TR uses positions only. `predict_shots` supports batch prediction.
Released calibration defaults live in `src/openxg/weights/defaults.json`.

Before the final test, the team reviews the reports and model card, runs
`python -m openxg freeze`, and commits `src/openxg/weights/FROZEN.json`.
Only then run `python -m openxg final-test --confirm` once together and commit
`reports/final/`. Neither command is part of `all`.

## Setup

### Windows PowerShell (keep everything local)

Run these commands from the repository folder. `%LOCALAPPDATA%` is local to
the computer and is not synchronized by OneDrive, so the virtual environment
and the several-GB data directory stay off OneDrive:

```powershell
# If the repository is currently inside OneDrive, clone it to a local folder first:
git clone https://github.com/aver-y/xG-model.git "$env:USERPROFILE\src\xG-model"
Set-Location "$env:USERPROFILE\src\xG-model"

$projectDir = (Get-Location).Path
$venvDir = Join-Path $env:LOCALAPPDATA "openxg-venv"
$dataDir = Join-Path $env:LOCALAPPDATA "openxg-data"

New-Item -ItemType Directory -Force -Path $dataDir | Out-Null
py -3.11 -m venv $venvDir
& "$venvDir\Scripts\Activate.ps1"
python -m pip install -e "${projectDir}[dev]"

# Use this directory for the current PowerShell session and future sessions.
$env:OPENXG_DATA_DIR = $dataDir
[Environment]::SetEnvironmentVariable("OPENXG_DATA_DIR", $dataDir, "User")
```

If the repository is already outside OneDrive, skip the `git clone` and
`Set-Location` lines. If PowerShell blocks activation, run
`Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once, then activate the
environment again.

### macOS/Linux

```bash
# macOS only: LightGBM requires the OpenMP runtime.
brew install libomp

python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

# Keep raw and generated data outside synced folders.
export OPENXG_DATA_DIR="$HOME/openxg-data"
```

The `OPENXG_DATA_DIR` setting controls raw data, caches, processed tables, and
locked test outputs. It defaults to `./data` only when the variable is not set.

## Rebuild everything

```bash
python -m openxg all     # development pipeline, including evaluation, studies, speed and model card
python -m pytest
```

Or run individual commands (`make data shots summary test` covers the data preparation steps):

| command | output |
|---|---|
| `python -m openxg data` | StatsBomb open data checked out at the commit in `DATA_VERSION` (sparse: no `three-sixty/` unless `--with-360`) |
| `python -m openxg matches` | `processed/matches.parquet`: one row per match, with `has_360`, `single_team_season`, `is_final_test` |
| `python -m openxg split` | `splits/final_test.csv` (committed; refuses to change) |
| `python -m openxg shots` | `processed/shots_dev.parquet`, `freeze_frames_dev.parquet`, `statsbomb_xg_dev.parquet`; the same for the test set under `locked/`; `reports/label_mismatches.csv` |
| `python -m openxg summary` | `reports/week1_summary.csv` (dev only) |
| `python -m openxg features` | Development and locked-test feature tables for T0–T2/TR |
| `python -m openxg threesixty` | 360 frames and T3 feature tables |
| `python -m openxg train` | Nested leave-one-competition-out tuning, calibration, predictions, model weights, and `reports/tuning/` logs |
| `python -m openxg speed` | Prediction latency and throughput in `reports/speed.csv`; requires trained weights |
| `python -m openxg evaluate` | Evaluation tables, comparisons and figures in `reports/eval/` |
| `python -m openxg study360` | T2 versus T3 on matched 360 shots in `reports/study360/` |
| `python -m openxg robustness` | Tracking perturbation studies in `reports/robustness/` |
| `python -m openxg sanity` | Mirror symmetry, surfaces and ray checks in `reports/sanity/` |
| `python -m openxg stability` | Team-xG split-half results in `reports/stability/` |
| `python -m openxg card` | Regenerates the results section of `reports/model_card.md` |
| `python -m openxg freeze` | Records weight hashes and code commit in `weights/FROZEN.json` |
| `python -m openxg final-test --confirm` | Scores the frozen models on the locked test set, once after team review |

Training supports `--kinds logreg lgbm lgbm_free`, `--sets T0 T1 T2 TR`, and
`--jobs N`. Calibration uses inner out-of-fold predictions from training
competitions only. Run the focused model checks with
`python -m pytest tests/test_models.py`; the development-grid monotonicity check
requires built shot and feature tables.

## Data decisions

- **Pinned data.** `DATA_VERSION` holds the open-data commit. Never use `statsbomb.load_open_data()` in the pipeline; it reads GitHub's live branch.
- **Final test set** (set aside before any shot was read, used once at the end): AFCON 2023 (1267/107), Euro 2024 (55/282), Copa América 2024 (223/282), Women's Euro 2025 (53/315). Load it only with `load_shots(final=True)`. Euro 2020 and Women's Euro 2022 stay in dev.
- **Leave-one-competition-out folds** use `competition_id`, pooling seasons (La Liga is one fold).
- **Single-team seasons**: one team plays in ≥ 75% of the season's matches (Barcelona's La Liga years, one-match finals, ...). Flagged, not dropped.
- **Shots**: every StatsBomb shot outside shoot-outs (period 5). Penalties are kept and flagged with `is_penalty`. Own goals are not shots but count towards the score.
- **Coordinates**: kloppy's StatsBomb system (half-cell shift applied), attacking towards x = 120, goal centre (120, 40), posts at y = 36 and 44. Freeze frames get the same shift as their shot.
- **No post-shot information**: columns come from an allowlist in `src/openxg/shots.py`; `statsbomb_xg` lives in its own file for the comparison only. `tests/test_leakage.py` rebuilds every fixture shot from only the events before it and checks the row is unchanged.
- `open_goal` and `one_on_one` are StatsBomb annotator judgements made before the shot; they are in the table, but no feature set in the proposal uses them yet.

Data: [StatsBomb Open Data](https://github.com/statsbomb/open-data), used under its non-commercial licence with attribution. Released weights carry the same non-commercial and attribution terms. Code: MIT.

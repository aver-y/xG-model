# OpenXG

OpenXG estimates the chance that a football shot will go in. Add up those probabilities to get a team's expected goals, or xG, for a match or a season.

**OpenXG: How well do shot probabilities transfer across football competitions?**  
Jonah Pasquantonio, Avery Zeng and Austin Thambipillai  
Carleton University, COMP 5118, CARDS P2-a

[Predict one shot](#predict-one-shot) · [Choose a model](#choose-a-model) · [Check the paper's results](#check-the-papers-results) · [Model card](reports/model_card.md)

## What we found

At Euro 2024, our main model, LightGBM T2, predicted 116 goals from non-penalty shots. Teams scored 98. At Women's Euro 2025, it predicted 88 and teams scored 95. Those errors partly cancel when you combine the tournaments. A coach looking at just one tournament could mistake a gap like that for unusually good or poor finishing.

We compared OpenXG with StatsBomb's own xG on the same 4,069 non-penalty shots across four tournaments. Lower Brier scores and lower log loss mean more accurate predictions.

| Model | What it knows about the shot | Brier score | Log loss |
|---|---|---:|---:|
| Logistic regression T0 | Location | 0.07609 | 0.27531 |
| Logistic regression T2 | Location, event details and player positions | 0.06902 | 0.24551 |
| LightGBM T1 | Location and event details | 0.07131 | 0.25497 |
| LightGBM TR | Location and player positions | 0.06970 | 0.24798 |
| LightGBM T2 | Location, event details and player positions | 0.06829 | 0.24245 |
| StatsBomb | The xG value StatsBomb supplies for each shot | 0.06849 | 0.24562 |

Knowing where the keeper and defenders stood helped more than switching from logistic regression to LightGBM. **We found no clear winner between LightGBM T2 and StatsBomb.** The 95% confidence intervals for both score differences included zero.

We also compared two models on 2,102 shots with StatsBomb 360 coverage. Once we knew where players stood at the shot, adding the camera view and player positions at the last pass did little to improve calibration.

<details>
<summary>How often did teams score at the probabilities T2 predicted?</summary>

The dashed line shows perfect agreement. Below it, teams scored less often than the model predicted. For example, T2 gave 575 shots a 10% to 20% chance of going in. Its average prediction was 14.05%. Teams scored on 67 of those shots, or 11.65%.

![LightGBM T2 calibration on the final test. Most shots fall below 10% xG, and the model overestimates the scoring rate in the next band.](reports/final/figures/reliability_lgbm_T2_none.png)

</details>

## Predict one shot

OpenXG 1.0.0 includes the [model weights](src/openxg/weights/). You can run this example on a CPU without downloading match data or training a model.

You'll need Git and Python 3.11 or later. The examples use Python 3.13. If you already have the repository, open its root folder and skip to the instructions for your operating system.

```sh
git clone https://github.com/aver-y/xG-model.git
cd xG-model
```

### macOS and Linux

On macOS, install the OpenMP runtime for LightGBM with `brew install libomp`.

```sh
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
```

### Windows PowerShell

Keep the repository outside OneDrive so it won't sync your virtual environment.

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
```

If PowerShell blocks activation, skip that line and use `.\.venv\Scripts\python.exe` instead of `python` for the remaining commands.

### Try it

Run `python` in the same terminal and paste this example. The player shoots from 12 yards out, directly in front of goal, during open play in a women's match.

```python
from openxg import predict_shot

shot = {"x": 108.0, "y": 40.0, "gender": "female"}
xg = predict_shot(shot, model="logreg", feature_set="T0")
print(f"{xg:.1%}")
```

You should see `14.2%`. The model only knows the shot location and the competition's gender category. It gives the same estimate whether two defenders block the goal or the striker has a clear shot.

## Choose a model

`predict_shot` defaults to LightGBM T2. To use logistic regression instead, set `model="logreg"`. Both models take `x`, `y` and `gender`. Choose `feature_set` based on what else you know about the shot.

| Information beyond location and gender | `feature_set` |
|---|---|
| No other information | `T0` |
| Event details such as body part, technique and pressure | `T1` |
| Player positions at the shot, but no event details | `TR` |
| Both event details and player positions | `T2` |

A freeze frame records where the other players stood when the shooter struck the ball. If you don't have one, choose T0 or T1 rather than passing an empty frame. TR works with tracking data, but you still need to identify the shot and its location.

The [input guide](docs/features.md) explains each field. We use T3 for the [360 study](reports/study360/) only. You can't pass it to `predict_shot`.

<details>
<summary>Coordinates, player positions and batches</summary>

Use StatsBomb coordinates in yards on a 120 by 80 pitch. Both teams attack towards `x = 120`. The goal centre sits at `(120, 40)` and the posts at `y = 36` and `y = 44`.

For TR and T2, pass `freeze_frame` as a list of the other players at the moment of the shot. Leave out the shooter. Give each player an `x`, a `y` and two booleans, `teammate` and `is_keeper`. Use the same coordinate system for the shot and every player.

For a batch, call `predict_shots(shots, freeze_frames)` with pandas DataFrames. Give each shot a unique `shot_id` and use that ID on every player row for the shot. The function returns one probability per shot in the original order. See the [prediction API](src/openxg/predict.py) for field names and defaults.

</details>

## How we tested OpenXG

We developed the models on 95,677 non-penalty shots from 3,795 matches in 22 competitions. We held out whole competitions in turn. Within each round, we used only the remaining competitions to tune the models and compare Platt scaling, isotonic regression and no adjustment.

We froze the models before the final test. We then scored 166 matches from the 2023 Africa Cup of Nations, Copa América 2024, Euro 2024 and Women's Euro 2025. The [match list](splits/final_test.csv) identifies each game. Earlier editions of both European tournaments stayed in development.

We kept StatsBomb's xG in a separate table for comparison. OpenXG never uses it to predict a shot. We don't know whether StatsBomb trained its own model on any of the final matches.

Use xG to compare the chances teams create and concede. It can't tell you how well an individual player finishes. For more on missing players and errors in tracking data, see the [model card](reports/model_card.md#limitations).

<details>
<summary>Which shots and seasons count?</summary>

We exclude shoot-outs. Own goals change the score but don't count as shots for the attacking team. We keep penalties separate from the comparisons above. For `shot_type="Penalty"`, the API returns the development conversion rate of 76.7%.

Some seasons follow one club. We flag seasons where one team played at least 75% of the matches in the sample. We also [repeat the comparison without those seasons](reports/eval/no_single_team/).

The [study protocol](docs/preregistration.md) covers the split, scoring rules and amendments. The [proposal response](reports/feedback_response.md) explains why we chose them.

</details>

## Check the paper's results

You can check the numbers in the paper without running any code. The [final run record](reports/final/RUN.json) lists the code revision, data version and hashes of the files we used.

| In the paper | Where to look |
|---|---|
| Table 1. Development scores | [Scores before recalibration](reports/eval/metrics_pooled.csv), select `calibration=none` |
| Table 2. Final scores | [Final scores](reports/final/metrics_pooled.csv) and [calibration choices](src/openxg/weights/defaults.json) |
| Table 3. Differences between models | [Development comparisons](reports/eval/paired.csv) and [final comparisons](reports/final/paired.csv) |
| Table 4. What StatsBomb 360 adds | [Development scores](reports/study360/metrics_pooled.csv) and [final scores](reports/final/study360/metrics_pooled.csv), compare `T2_360` and `T3` with LightGBM and Platt scaling |
| Figure 2. Calibration | [Shots by probability band](reports/final/reliability.csv) and [tournament estimates](reports/final/metrics_by_competition.csv) |
| Section 8. Team performance and tracking errors | [Season halves](reports/stability/split_half.csv), [position errors](reports/robustness/grid_summary.csv) and [missed shots](reports/robustness/detection_error.csv) |

The paper uses logistic T0 **without recalibration** as its reference. The quick example uses the release default, isotonic regression. To match the paper's reference, pass `calibration="none"` to `predict_shot`.

## Rebuild the development results

**A rebuild replaces the model weights and development reports.** Use a separate copy of the repository and allow several GB for the data download. Skip this step if you only want to make predictions or check the final scores.

<details>
<summary>Data location, commands and tests</summary>

Follow the installation steps in the separate copy. Run the commands below in your terminal, not the Python prompt.

OpenXG puts downloads, caches and shot tables in `data/` by default. To keep them outside a synced folder, set `OPENXG_DATA_DIR` to a fresh directory in your current terminal. This setting doesn't move existing files or change where OpenXG writes weights and reports.

On macOS or Linux:

```sh
export OPENXG_DATA_DIR="$HOME/openxg-data"
```

In Windows PowerShell:

```powershell
$env:OPENXG_DATA_DIR = Join-Path $env:LOCALAPPDATA "openxg-data"
```

Run these commands from the repository root:

```sh
python -m openxg all
python -m pytest
```

`all` fetches the StatsBomb revision in [DATA_VERSION](DATA_VERSION), including 360 data. It prepares separate development and locked test tables, trains on development shots and rebuilds the development reports. It doesn't freeze models or score the locked test set.

We used random seed `5118`. [pyproject.toml](pyproject.toml) lists the package versions. Our [timing measurements](reports/speed.csv) cover prediction on an AMD processor running Windows, not the time to retrain the models.

To run one stage at a time, put `python -m openxg` before each command. For example, `python -m openxg evaluate` calculates scores from the predictions that `train` saved.

| Commands in order | What they produce |
|---|---|
| `data --with-360`, `matches`, `split` | The source data, match list and fixed test split |
| `shots`, `summary`, `features`, `threesixty` | Shot tables, player positions and model inputs |
| `train`, `evaluate` | Weights, [tuning records](reports/tuning/) and [development scores](reports/eval/) |
| `study360`, `robustness`, `sanity`, `stability` | The 360 comparison, tracking experiments, geometry checks and team results |
| `speed`, `card` | Prediction timings and the results section of the model card |

After you prepare the data, you can try a smaller training run with two workers. This skips some models, so it won't reproduce every table.

```sh
python -m openxg train --kinds logreg lgbm --sets T0 T2 --jobs 2
```

The [tests](tests/) check, among other things, that [later events don't change a shot's inputs](tests/test_leakage.py). To check the models alone, run `python -m pytest tests/test_models.py`. Some checks need the development tables.

</details>

We ran the final test once. Use the [weight hashes](src/openxg/weights/FROZEN.json) to identify the models behind the [final reports](reports/final/). Don't tune a new model on those results. The [evaluation code](src/openxg/final.py) checks the hashes and requires a clean working tree and a recorded reason for any repeat run.

## Cite the paper

```bibtex
@unpublished{pasquantonio2026openxg,
  title  = {{OpenXG}: How well do shot probabilities transfer across football competitions?},
  author = {Pasquantonio, Jonah and Zeng, Avery and Thambipillai, Austin},
  year   = {2026},
  note   = {COMP 5118 course paper, Carleton University},
  url    = {https://github.com/aver-y/xG-model}
}
```

## Licence and attribution

We release the code under the MIT licence. [StatsBomb Open Data](https://github.com/statsbomb/open-data) supplied the match events and player positions. Use the data and model weights only for non-commercial work and credit StatsBomb.

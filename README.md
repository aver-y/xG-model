# OpenXG

An open, calibrated expected-goals model for unseen competitions (COMP 5118, CARDS P2-a).

## Setup

```bash
python -m venv .venv
.venv/Scripts/activate            # Windows; `source .venv/bin/activate` elsewhere
pip install -e ".[dev]"
```

The raw data is several GB. Keep it out of synced folders (OneDrive, Dropbox) by
pointing `OPENXG_DATA_DIR` somewhere local, e.g.
`setx OPENXG_DATA_DIR C:\Users\<you>\openxg-data` (Windows) or
`export OPENXG_DATA_DIR=~/openxg-data`. It defaults to `./data`.

## Rebuild everything

```bash
python -m openxg all     # data -> matches -> split -> shots -> summary
python -m pytest
```

Or step by step (`make data shots summary test` does the same where `make` exists):

| command | output |
|---|---|
| `python -m openxg data` | StatsBomb open data checked out at the commit in `DATA_VERSION` (sparse: no `three-sixty/` unless `--with-360`) |
| `python -m openxg matches` | `processed/matches.parquet`: one row per match, with `has_360`, `single_team_season`, `is_final_test` |
| `python -m openxg split` | `splits/final_test.csv` (committed; refuses to change) |
| `python -m openxg shots` | `processed/shots_dev.parquet`, `freeze_frames_dev.parquet`, `statsbomb_xg_dev.parquet`; the same for the test set under `locked/`; `reports/label_mismatches.csv` |
| `python -m openxg summary` | `reports/week1_summary.csv` (dev only) |

## Data decisions

- **Pinned data.** `DATA_VERSION` holds the open-data commit. Never use `statsbomb.load_open_data()` in the pipeline; it reads GitHub's live branch.
- **Final test set** (set aside before any shot was read, used once at the end): AFCON 2023 (1267/107), Euro 2024 (55/282), Copa América 2024 (223/282), Women's Euro 2025 (53/315). Load it only with `load_shots(final=True)`. Euro 2020 and Women's Euro 2022 stay in dev.
- **Leave-one-competition-out folds** use `competition_id`, pooling seasons (La Liga is one fold).
- **Single-team seasons**: one team plays in ≥ 90% of the season's matches (Barcelona's La Liga years, one-match finals, ...). Flagged, not dropped.
- **Shots**: every StatsBomb shot outside shoot-outs (period 5). Penalties are kept and flagged with `is_penalty`. Own goals are not shots but count towards the score.
- **Coordinates**: kloppy's StatsBomb system (half-cell shift applied), attacking towards x = 120, goal centre (120, 40), posts at y = 36 and 44. Freeze frames get the same shift as their shot.
- **No post-shot information**: columns come from an allowlist in `src/openxg/shots.py`; `statsbomb_xg` lives in its own file for the comparison only. `tests/test_leakage.py` rebuilds every fixture shot from only the events before it and checks the row is unchanged.
- `open_goal` and `one_on_one` are StatsBomb annotator judgements made before the shot; they are in the table, but no feature set in the proposal uses them yet.

Data: [StatsBomb Open Data](https://github.com/statsbomb/open-data), used under its non-commercial licence with attribution. Code: MIT.

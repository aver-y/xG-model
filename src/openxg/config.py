"""Paths and constants shared by the pipeline.

All large files live under DATA_DIR, which defaults to ``<repo>/data`` but can be
moved with the OPENXG_DATA_DIR environment variable (e.g. outside a synced folder).
"""

from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = Path(os.environ.get("OPENXG_DATA_DIR", REPO_ROOT / "data")).resolve()

OPEN_DATA_URL = "https://github.com/statsbomb/open-data"
RAW_REPO = DATA_DIR / "raw" / "open-data"
RAW = RAW_REPO / "data"

PROCESSED = DATA_DIR / "processed"
CACHE = DATA_DIR / "cache" / "shots"
LOCKED = DATA_DIR / "locked"

MATCHES = PROCESSED / "matches.parquet"
SHOTS_DEV = PROCESSED / "shots_dev.parquet"
FREEZE_DEV = PROCESSED / "freeze_frames_dev.parquet"
SBXG_DEV = PROCESSED / "statsbomb_xg_dev.parquet"
SHOTS_TEST = LOCKED / "shots_test.parquet"
FREEZE_TEST = LOCKED / "freeze_frames_test.parquet"
SBXG_TEST = LOCKED / "statsbomb_xg_test.parquet"

SPLITS = REPO_ROOT / "splits"
FINAL_TEST_CSV = SPLITS / "final_test.csv"
REPORTS = REPO_ROOT / "reports"

# Features (dev under processed/, test under locked/; only builders write the locked ones).
FEATURES_DEV = PROCESSED / "features_dev.parquet"
FEATURES_TEST = LOCKED / "features_test.parquet"
RAW_360 = RAW / "three-sixty"
FRAMES360_DEV = PROCESSED / "threesixty_frames_dev.parquet"
VISIBLE360_DEV = PROCESSED / "threesixty_visible_dev.parquet"
FEATURES360_DEV = PROCESSED / "features360_dev.parquet"
FRAMES360_TEST = LOCKED / "threesixty_frames_test.parquet"
VISIBLE360_TEST = LOCKED / "threesixty_visible_test.parquet"
FEATURES360_TEST = LOCKED / "features360_test.parquet"

# Models and predictions.
PREDICTIONS_DEV = PROCESSED / "predictions_dev.parquet"
PREDICTIONS_ABLATION_DEV = PROCESSED / "predictions_ablation_dev.parquet"
PREDICTIONS_NO_SINGLE_DEV = PROCESSED / "predictions_no_single_team_dev.parquet"
PREDICTIONS_360_DEV = PROCESSED / "predictions_360_dev.parquet"
MODELS = DATA_DIR / "models"
LOCO_MODELS = MODELS / "loco"
WEIGHTS = Path(__file__).resolve().parent / "weights"
FROZEN = WEIGHTS / "FROZEN.json"

# Reports (committed, dev only except reports/final, written once by final.py).
TUNING = REPORTS / "tuning"
EVAL = REPORTS / "eval"
STUDY360 = REPORTS / "study360"
ROBUSTNESS = REPORTS / "robustness"
SANITY = REPORTS / "sanity"
STABILITY = REPORTS / "stability"
FINAL_REPORTS = REPORTS / "final"

SEED = 5118


def data_version() -> str:
    return (REPO_ROOT / "DATA_VERSION").read_text().strip()

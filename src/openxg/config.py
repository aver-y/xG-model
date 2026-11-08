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


def data_version() -> str:
    return (REPO_ROOT / "DATA_VERSION").read_text().strip()

"""Loaders for the built tables. The locked test set needs ``final=True``."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from openxg import config


def _pick(dev: Path, test: Path, final: bool) -> pd.DataFrame:
    if final:
        print("WARNING: loading the locked final-test set. This should happen once, at the end.")
        return pd.read_parquet(test)
    return pd.read_parquet(dev)


def load_shots(final: bool = False) -> pd.DataFrame:
    return _pick(config.SHOTS_DEV, config.SHOTS_TEST, final)


def load_freeze_frames(final: bool = False) -> pd.DataFrame:
    return _pick(config.FREEZE_DEV, config.FREEZE_TEST, final)


def load_statsbomb_xg(final: bool = False) -> pd.DataFrame:
    return _pick(config.SBXG_DEV, config.SBXG_TEST, final)


def load_matches() -> pd.DataFrame:
    return pd.read_parquet(config.MATCHES)

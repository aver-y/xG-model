"""Public prediction API for the released models (EC1).

    >>> from openxg import predict_shot
    >>> shot = {"x": 108.0, "y": 40.0, "gender": "male", "body_part": "Right Foot"}
    >>> frame = [{"x": 119.0, "y": 40.0, "teammate": False, "is_keeper": True}]
    >>> predict_shot(shot, frame, model="lgbm", feature_set="TR")

Coordinates are kloppy's StatsBomb frame in yards (pitch 120 x 80, attacking towards
x = 120, goal centre (120, 40)). The freeze frame lists the *other* players at the moment of
the shot (not the shooter). Feature sets need these shot fields:

- T0: ``x``, ``y``, ``gender``
- TR: T0 + the freeze frame (our tracking pipeline; TR assumes the shot was detected)
- T1: T0 + StatsBomb annotations (body_part, technique, shot_type, play_pattern,
  assist_type/style/height, first_time, under_pressure, prev_shot_same_possession,
  secs_since_prev_shot, team_score_before, opp_score_before)
- T2: T1 + the freeze frame

Missing annotation fields take neutral defaults (no assist, not a rebound, level score).
Penalties (``shot_type == "Penalty"``) get the fixed training penalty rate.
"""

from __future__ import annotations

import json
import time
from functools import lru_cache

import numpy as np
import pandas as pd

from openxg import config
from openxg.features import FEATURE_SETS, build_features

SHOT_DEFAULTS = {
    "gender": "male", "body_part": "Right Foot", "technique": "Normal", "shot_type": "Open Play",
    "play_pattern": "Regular Play", "assist_type": None, "assist_style": None, "assist_height": None,
    "first_time": False, "under_pressure": False, "prev_shot_same_possession": False,
    "secs_since_prev_shot": np.nan, "team_score_before": 0, "opp_score_before": 0,
}
FF_COLUMNS = ["shot_id", "x", "y", "teammate", "is_keeper"]
RELEASED = [(k, s) for k in ("lgbm", "logreg") for s in ("T0", "T1", "T2", "TR")]


@lru_cache(maxsize=None)
def defaults() -> dict:
    path = config.WEIGHTS / "defaults.json"
    return json.loads(path.read_text()) if path.exists() else {}


@lru_cache(maxsize=None)
def load(model: str = "lgbm", feature_set: str = "T2"):
    """(model, calibrators, metadata) of a released model, cached."""
    from openxg.models import load_model

    stem = config.WEIGHTS / f"{model}_{feature_set}"
    if not stem.with_name(stem.name + ".json").exists():
        raise FileNotFoundError(f"no released weights for {model}/{feature_set} in {config.WEIGHTS}")
    return load_model(stem)


def _frames(shots: pd.DataFrame | dict) -> pd.DataFrame:
    df = pd.DataFrame([shots]) if isinstance(shots, dict) else shots.copy()
    for k, v in SHOT_DEFAULTS.items():
        if k not in df:
            df[k] = v
    if "shot_id" not in df:
        df["shot_id"] = [f"shot{i}" for i in range(len(df))]
    df["is_penalty"] = df["shot_type"].eq("Penalty")
    return df.reset_index(drop=True)


def predict_shots(shots: pd.DataFrame, freeze_frames: pd.DataFrame | None = None, model: str = "lgbm",
                  feature_set: str = "T2", calibration: str | None = None) -> np.ndarray:
    """xG for every row of ``shots``; ``freeze_frames`` is a long table keyed by ``shot_id``."""
    df = _frames(shots)
    ff = freeze_frames if freeze_frames is not None else pd.DataFrame(columns=FF_COLUMNS)
    m, cals, meta = load(model, feature_set)
    cal = calibration or defaults().get(f"{model}_{feature_set}", "platt")
    if m.schema.features != FEATURE_SETS[feature_set]:
        raise RuntimeError(f"weights for {model}/{feature_set} were trained on different features")
    p = cals[cal].transform(m.predict_proba(m.schema.encode(build_features(df, ff))))
    return np.where(df["is_penalty"].to_numpy(), meta["penalty_rate"], p)


def predict_shot(shot: dict, freeze_frame: list[dict] | None = None, model: str = "lgbm",
                 feature_set: str = "T2", calibration: str | None = None) -> float:
    """xG of one shot. ``freeze_frame``: list of {x, y, teammate, is_keeper} for the other players."""
    rows = [{"shot_id": "shot0", **p} for p in (freeze_frame or [])]
    ff = pd.DataFrame(rows, columns=FF_COLUMNS) if rows else pd.DataFrame(columns=FF_COLUMNS)
    ff = ff.astype({"x": float, "y": float, "teammate": bool, "is_keeper": bool})
    return float(predict_shots(pd.DataFrame([{**shot, "shot_id": "shot0"}]), ff, model, feature_set, calibration)[0])


def benchmark(n_single: int = 1000) -> pd.DataFrame:
    """Latency of ``predict_shot`` and batch throughput for each released model (dev shots)."""
    import platform

    shots = pd.read_parquet(config.SHOTS_DEV)
    ff = pd.read_parquet(config.FREEZE_DEV)
    sample = shots[~shots["is_penalty"]].sample(n_single, random_state=config.SEED)
    frames = {sid: g[["x", "y", "teammate", "is_keeper"]].to_dict("records") for sid, g in
              ff[ff["shot_id"].isin(sample["shot_id"])].groupby("shot_id")}
    rows = []
    for model, fs in RELEASED:
        try:
            load(model, fs)
        except FileNotFoundError:
            continue
        recs = sample.to_dict("records")
        predict_shot(recs[0], frames.get(recs[0]["shot_id"], []), model, fs)  # warm up
        times = []
        for r in recs:
            t = time.perf_counter()
            predict_shot(r, frames.get(r["shot_id"], []), model, fs)
            times.append(time.perf_counter() - t)
        t = time.perf_counter()
        predict_shots(shots, ff, model, fs)
        batch = time.perf_counter() - t
        rows.append({"model": model, "feature_set": fs,
                     "single_median_ms": 1000 * float(np.median(times)), "single_p95_ms": 1000 * float(np.quantile(times, 0.95)),
                     "batch_shots": len(shots), "batch_seconds": batch, "batch_shots_per_s": len(shots) / batch,
                     "machine": f"{platform.processor() or platform.machine()} / {platform.system()}"})
    out = pd.DataFrame(rows).round(4)
    out.to_csv(config.REPORTS / "speed.csv", index=False, lineterminator="\n")
    print(out.to_string(index=False))
    return out

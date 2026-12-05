"""Logistic regression and LightGBM behind one interface (preregistration §4).

Models work on a float matrix produced by ``Schema.encode``: numeric and boolean features
as floats, categoricals as integer codes into a fixed vocabulary. A fitted model remembers
which codes it saw in training; any other code (a category that only appears in a held-out
competition) becomes missing, which LightGBM routes as missing and logistic regression
encodes as all-zero one-hot columns. Fitted models serialise to JSON (plus LightGBM's own
text format), never pickle.
"""

from __future__ import annotations

import gzip
import json
from dataclasses import dataclass, field

import lightgbm as lgb
import numpy as np
import pandas as pd

from openxg import config
from openxg.evaluation import EPS
from openxg.features import CATEGORICAL, MONOTONE

N_CONFIGS = 25
KINDS = ("logreg", "lgbm", "lgbm_free")


@dataclass
class Schema:
    features: list[str]
    vocab: dict[str, list[str]] = field(default_factory=dict)

    @classmethod
    def from_frame(cls, df: pd.DataFrame, features: list[str]) -> "Schema":
        vocab = {c: sorted(df[c].astype(str).unique().tolist()) for c in features if c in CATEGORICAL}
        return cls(list(features), vocab)

    @property
    def cat_index(self) -> list[int]:
        return [i for i, c in enumerate(self.features) if c in self.vocab]

    def encode(self, df: pd.DataFrame) -> np.ndarray:
        cols = []
        for c in self.features:
            if c in self.vocab:
                codes = pd.Categorical(df[c].astype(str), categories=self.vocab[c]).codes.astype(float)
                codes[codes < 0] = np.nan
                cols.append(codes)
            else:
                cols.append(df[c].to_numpy(dtype=float))
        return np.column_stack(cols) if cols else np.empty((len(df), 0))

    def to_dict(self) -> dict:
        return {"features": self.features, "vocab": self.vocab}

    @classmethod
    def from_dict(cls, d: dict) -> "Schema":
        return cls(list(d["features"]), {k: list(v) for k, v in d["vocab"].items()})


def _mask_unseen(X: np.ndarray, seen: dict[int, list[int]]) -> np.ndarray:
    if not seen:
        return X
    X = X.copy()
    for j, codes in seen.items():
        col = X[:, j]
        X[~np.isin(col, codes), j] = np.nan
    return X


def _seen_codes(X: np.ndarray, cat_index: list[int]) -> dict[int, list[int]]:
    return {j: sorted(int(v) for v in np.unique(X[:, j][~np.isnan(X[:, j])])) for j in cat_index}


class LogRegModel:
    """L2 logistic regression with fixed transforms (preregistration §4.1)."""

    kind = "logreg"

    def __init__(self, schema: Schema, params: dict):
        self.schema, self.params = schema, dict(params)
        self.state: dict = {}

    def _design(self, X: np.ndarray) -> np.ndarray:
        s = self.state
        X = _mask_unseen(X, {int(k): v for k, v in s["seen"].items()})
        feats = self.schema.features
        num_idx = [i for i in range(len(feats)) if i not in self.schema.cat_index]
        num = [X[:, i] for i in num_idx]
        if "distance" in feats and "angle" in feats:
            d, a = X[:, feats.index("distance")], X[:, feats.index("angle")]
            num += [np.log(np.maximum(d, 1e-3)), d * a]
        Z = np.column_stack(num) if num else np.empty((len(X), 0))
        Z = (Z - np.asarray(s["mean"])) / np.asarray(s["scale"])
        onehots = []
        for j in self.schema.cat_index:
            codes = np.asarray(s["seen"][str(j)] if str(j) in s["seen"] else s["seen"][j])
            col = X[:, j]
            onehots.append((col[:, None] == codes[None, :]).astype(float))
        return np.column_stack([Z, *onehots]) if onehots else Z

    def fit(self, X: np.ndarray, y: np.ndarray) -> "LogRegModel":
        from sklearn.linear_model import LogisticRegression

        seen = _seen_codes(X, self.schema.cat_index)
        feats = self.schema.features
        num_idx = [i for i in range(len(feats)) if i not in self.schema.cat_index]
        num = [X[:, i] for i in num_idx]
        if "distance" in feats and "angle" in feats:
            d, a = X[:, feats.index("distance")], X[:, feats.index("angle")]
            num += [np.log(np.maximum(d, 1e-3)), d * a]
        Z = np.column_stack(num) if num else np.empty((len(X), 0))
        mean, scale = Z.mean(axis=0), Z.std(axis=0)
        scale[scale == 0] = 1.0
        self.state = {"seen": {str(k): v for k, v in seen.items()}, "mean": mean.tolist(), "scale": scale.tolist()}
        D = self._design(X)
        lr = LogisticRegression(C=float(self.params["C"]), solver="lbfgs", max_iter=5000)
        lr.fit(D, y.astype(int))
        self.state["coef"] = lr.coef_.ravel().tolist()
        self.state["intercept"] = float(lr.intercept_[0])
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        D = self._design(X)
        eta = D @ np.asarray(self.state["coef"]) + self.state["intercept"]
        return np.clip(1 / (1 + np.exp(-eta)), EPS, 1 - EPS)

    def to_dict(self) -> dict:
        return {"kind": self.kind, "schema": self.schema.to_dict(), "params": self.params, "state": self.state}

    @classmethod
    def from_dict(cls, d: dict) -> "LogRegModel":
        m = cls(Schema.from_dict(d["schema"]), d["params"])
        m.state = d["state"]
        return m


class LGBMModel:
    """Gradient-boosted trees with monotone distance/angle constraints (preregistration §4.2-4.3)."""

    kind = "lgbm"

    def __init__(self, schema: Schema, params: dict, monotone: bool = True):
        self.schema, self.params, self.monotone = schema, dict(params), monotone
        self.seen: dict[int, list[int]] = {}
        self.booster: lgb.Booster | None = None

    def lgb_params(self) -> dict:
        p = self.params
        out = {
            "objective": "binary",
            "learning_rate": float(p["learning_rate"]),
            "num_leaves": int(p["num_leaves"]),
            "min_data_in_leaf": int(p["min_child_samples"]),
            "lambda_l2": float(p["reg_lambda"]),
            "feature_fraction": float(p["colsample_bytree"]),
            "bagging_fraction": float(p["subsample"]),
            "bagging_freq": 1,
            "deterministic": True,
            "force_row_wise": True,
            "num_threads": 1,
            "seed": config.SEED,
            "verbose": -1,
        }
        if self.monotone:
            mono = [MONOTONE.get(c, 0) for c in self.schema.features]
            if any(mono):
                out["monotone_constraints"] = mono
                out["monotone_constraints_method"] = "intermediate"
        return out

    def fit(self, X: np.ndarray, y: np.ndarray) -> "LGBMModel":
        self.seen = _seen_codes(X, self.schema.cat_index)
        ds = lgb.Dataset(
            _mask_unseen(X, self.seen), label=y.astype(float), feature_name=self.schema.features,
            categorical_feature=self.schema.cat_index or "auto", free_raw_data=True,
        )
        self.booster = lgb.train(self.lgb_params(), ds, num_boost_round=int(self.params["n_estimators"]))
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        p = self.booster.predict(_mask_unseen(X, self.seen), num_threads=1)
        return np.clip(p, EPS, 1 - EPS)

    def to_dict(self) -> dict:
        return {"kind": "lgbm" if self.monotone else "lgbm_free", "schema": self.schema.to_dict(),
                "params": self.params, "monotone": self.monotone,
                "seen": {str(k): v for k, v in self.seen.items()}}

    def model_bytes(self) -> bytes:
        """The booster as gzip-compressed LightGBM text, with a fixed mtime so bytes are stable."""
        return gzip.compress(self.booster.model_to_string().encode(), mtime=0)

    @classmethod
    def from_dict(cls, d: dict, model_bytes: bytes) -> "LGBMModel":
        m = cls(Schema.from_dict(d["schema"]), d["params"], monotone=d["monotone"])
        m.seen = {int(k): v for k, v in d["seen"].items()}
        m.booster = lgb.Booster(model_str=gzip.decompress(model_bytes).decode())
        return m


def make_model(kind: str, schema: Schema, params: dict):
    if kind == "logreg":
        return LogRegModel(schema, params)
    if kind in ("lgbm", "lgbm_free"):
        return LGBMModel(schema, params, monotone=(kind == "lgbm"))
    raise ValueError(f"unknown model kind {kind!r}")


def sample_configs(kind: str, n: int = N_CONFIGS, seed: int = config.SEED) -> list[dict]:
    """The fixed random search space (preregistration §4.1-4.2). ``lgbm_free`` reuses lgbm's."""
    if kind == "logreg":
        rng = np.random.default_rng([seed, 0])
        return [{"C": float(10 ** rng.uniform(-4, 2))} for _ in range(n)]
    rng = np.random.default_rng([seed, 1])
    out = []
    for _ in range(n):
        out.append({
            "num_leaves": int(rng.choice([7, 15, 31, 63])),
            "learning_rate": float(np.exp(rng.uniform(np.log(0.01), np.log(0.1)))),
            "n_estimators": int(round(np.exp(rng.uniform(np.log(100), np.log(1000))))),
            "min_child_samples": int(rng.choice([20, 50, 100, 200, 400])),
            "reg_lambda": float(np.exp(rng.uniform(np.log(1e-3), np.log(10)))),
            "colsample_bytree": float(rng.uniform(0.5, 1.0)),
            "subsample": float(rng.uniform(0.6, 1.0)),
        })
    return out


# ---------------------------------------------------------------- saving

def save_model(model, calibrators: dict, path_stem, extra: dict | None = None) -> list:
    """Write ``<stem>.json`` (+ ``<stem>.txt.gz`` for LightGBM). Returns the paths written."""
    from pathlib import Path

    stem = Path(path_stem)
    stem.parent.mkdir(parents=True, exist_ok=True)
    meta = {"model": model.to_dict(), "calibrators": {k: c.to_dict() for k, c in calibrators.items()}}
    meta.update(extra or {})
    written = []
    if isinstance(model, LGBMModel):
        gz = stem.with_name(stem.name + ".txt.gz")
        gz.write_bytes(model.model_bytes())
        written.append(gz)
    js = stem.with_name(stem.name + ".json")
    # LF on every OS: the freeze manifest hashes these bytes (see .gitattributes).
    js.write_text(json.dumps(meta, indent=1, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    written.append(js)
    return written


def load_model(path_stem):
    """Inverse of ``save_model``: returns (model, calibrators, meta)."""
    from pathlib import Path

    from openxg.calibration import Calibrator

    stem = Path(path_stem)
    meta = json.loads(stem.with_name(stem.name + ".json").read_text(encoding="utf-8"))
    d = meta["model"]
    if d["kind"] == "logreg":
        model = LogRegModel.from_dict(d)
    else:
        model = LGBMModel.from_dict(d, stem.with_name(stem.name + ".txt.gz").read_bytes())
    cals = {k: Calibrator.from_dict(v) for k, v in meta["calibrators"].items()}
    return model, cals, meta

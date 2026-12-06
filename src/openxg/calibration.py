"""Post-hoc calibration (preregistration §4.4).

Calibrators are always fitted on out-of-fold predictions for *training* competitions only,
never on the competition being predicted. Both methods serialise to plain JSON, so released
models need no pickle.
"""

from __future__ import annotations

import numpy as np

from openxg.evaluation import EPS, calibration_slope, clip, logit

METHODS = ("none", "platt", "isotonic")


class Calibrator:
    def __init__(self, method: str = "none"):
        if method not in METHODS:
            raise ValueError(f"unknown calibration {method!r}; expected one of {METHODS}")
        self.method = method
        self.params: dict = {}

    def fit(self, p: np.ndarray, y: np.ndarray) -> "Calibrator":
        p, y = np.asarray(p, float), np.asarray(y, float)
        if self.method == "platt":
            a, b = calibration_slope(y, p)
            if not (np.isfinite(a) and np.isfinite(b)):
                a, b = 0.0, 1.0  # degenerate training data: leave predictions unchanged
            self.params = {"a": a, "b": b}
        elif self.method == "isotonic":
            from sklearn.isotonic import IsotonicRegression

            iso = IsotonicRegression(out_of_bounds="clip", y_min=EPS, y_max=1 - EPS, increasing=True)
            iso.fit(p, y)
            self.params = {"x": iso.X_thresholds_.tolist(), "y": iso.y_thresholds_.tolist()}
        return self

    def transform(self, p: np.ndarray) -> np.ndarray:
        p = np.asarray(p, float)
        if self.method == "platt":
            out = 1 / (1 + np.exp(-(self.params["a"] + self.params["b"] * logit(p))))
        elif self.method == "isotonic":
            x, y = np.asarray(self.params["x"]), np.asarray(self.params["y"])
            out = np.interp(np.clip(p, x[0], x[-1]), x, y)
        else:
            out = p
        return clip(out)

    def to_dict(self) -> dict:
        return {"method": self.method, "params": self.params}

    @classmethod
    def from_dict(cls, d: dict) -> "Calibrator":
        c = cls(d["method"])
        c.params = d["params"]
        return c


def fit_all(p_oof: np.ndarray, y: np.ndarray) -> dict[str, Calibrator]:
    return {m: Calibrator(m).fit(p_oof, y) for m in METHODS}

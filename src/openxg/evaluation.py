"""Folds, metrics, match bootstrap and meta-analysis (preregistration §4.4 and §5).

Everything is model-agnostic: a "prediction" is just a vector ``p`` aligned with labels,
match ids and competitions. The bootstrap resamples whole matches within each competition
and is implemented as integer match counts, so any metric becomes a weighted metric and no
index arrays are materialised.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from openxg import config

SMALL_FOLD_MAX_SHOTS = 500
EPS = 1e-6
N_BOOT = 1000
N_BOOT_SLOW = 500  # slope, intercept and AUC need a refit per replicate


# ---------------------------------------------------------------- folds

def fold_labels(shots: pd.DataFrame, small_max: int = SMALL_FOLD_MAX_SHOTS) -> np.ndarray:
    """Fold name per shot: ``str(competition_id)``, or ``"small"`` for tiny competitions."""
    counts = shots.groupby("competition_id").size()
    small = counts.index[counts < small_max]
    comp = shots["competition_id"].to_numpy()
    return np.where(np.isin(comp, small), "small", comp.astype(str)).astype(object)


def fold_order(names) -> list[str]:
    return sorted(set(names), key=lambda s: (s == "small", int(s) if s != "small" else 0))


def loco_folds(shots: pd.DataFrame, small_max: int = SMALL_FOLD_MAX_SHOTS) -> list[tuple[str, np.ndarray, np.ndarray]]:
    """Leave-one-competition-out folds: ``(fold_name, train_positions, test_positions)``.

    ``shots`` are the shots to model (non-penalty dev shots for the main study). Positions
    index into ``shots``. Folds are ordered by competition id with ``"small"`` last.
    """
    labels = fold_labels(shots, small_max)
    return [(name, np.flatnonzero(labels != name), np.flatnonzero(labels == name)) for name in fold_order(labels)]


def modelled(shots: pd.DataFrame) -> pd.Series:
    """Rows that the models predict: non-penalty shots."""
    return ~shots["is_penalty"].astype(bool)


def single_team_mask(shots: pd.DataFrame, matches: pd.DataFrame) -> np.ndarray:
    st = matches.set_index("match_id")["single_team_season"]
    return shots["match_id"].map(st).fillna(False).to_numpy(bool)


# ---------------------------------------------------------------- point metrics

def clip(p) -> np.ndarray:
    return np.clip(np.asarray(p, dtype=float), EPS, 1 - EPS)


def logit(p) -> np.ndarray:
    p = clip(p)
    return np.log(p / (1 - p))


def _w(y, w):
    return np.ones(len(y)) if w is None else np.asarray(w, dtype=float)


def brier(y, p, w=None) -> float:
    w = _w(y, w)
    return float(np.sum(w * (np.asarray(p, float) - y) ** 2) / w.sum())


def log_loss(y, p, w=None) -> float:
    w, p = _w(y, w), clip(p)
    return float(-np.sum(w * (y * np.log(p) + (1 - y) * np.log(1 - p))) / w.sum())


def auc(y, p, w=None) -> float:
    """Weighted ROC AUC with ties counted as half. NaN when only one class is present."""
    y = np.asarray(y, dtype=bool)
    w = _w(y, w)
    u, inv = np.unique(np.asarray(p, float), return_inverse=True)
    pos = np.bincount(inv, weights=w * y, minlength=len(u))
    neg = np.bincount(inv, weights=w * ~y, minlength=len(u))
    tp, tn = pos.sum(), neg.sum()
    if tp == 0 or tn == 0:
        return float("nan")
    below = np.cumsum(neg) - neg
    return float(np.sum(pos * (below + 0.5 * neg)) / (tp * tn))


def brier_skill(y, p, w=None) -> float:
    """1 - Brier / Brier of always predicting the group's own conversion rate."""
    w = _w(y, w)
    rate = np.sum(w * y) / w.sum()
    ref = rate * (1 - rate)
    return float(1 - brier(y, p, w) / ref) if ref > 0 else float("nan")


def goals_ratio(y, p, w=None) -> float:
    """Predicted over actual goals (descriptive only; no longer a target)."""
    w = _w(y, w)
    g = np.sum(w * y)
    return float(np.sum(w * np.asarray(p, float)) / g) if g > 0 else float("nan")


def _newton(X: np.ndarray, y: np.ndarray, w: np.ndarray, offset: np.ndarray, max_iter: int = 100, init=None):
    """Weighted logistic regression by Newton-Raphson. Returns (coef, cov) or (nan, nan)."""
    beta = np.zeros(X.shape[1]) if init is None or not np.all(np.isfinite(init)) else np.asarray(init, float).copy()
    for _ in range(max_iter):
        eta = np.clip(offset + X @ beta, -30, 30)
        mu = 1 / (1 + np.exp(-eta))
        grad = X.T @ (w * (y - mu))
        hess = (X * (w * mu * (1 - mu))[:, None]).T @ X
        try:
            step = np.linalg.solve(hess, grad)
        except np.linalg.LinAlgError:
            break
        beta = beta + step
        if np.max(np.abs(step)) < 1e-10:
            return beta, np.linalg.inv(hess)
    return np.full(X.shape[1], np.nan), np.full((X.shape[1], X.shape[1]), np.nan)


def calibration_intercept(y, p, w=None, init=None) -> float:
    """alpha: intercept of logit P(goal) = alpha + logit(p), i.e. slope fixed at 1."""
    y, w = np.asarray(y, float), _w(y, w)
    if np.sum(w * y) == 0 or np.sum(w * (1 - y)) == 0:
        return float("nan")
    coef, _ = _newton(np.ones((len(y), 1)), y, w, logit(p), init=None if init is None else [init])
    return float(coef[0])


def calibration_slope(y, p, w=None, init=None) -> tuple[float, float]:
    """(a, beta) of logit P(goal) = a + beta * logit(p)."""
    y, w = np.asarray(y, float), _w(y, w)
    lp = logit(p)
    # A slope needs predictions that vary; for a (near-)constant prediction it is undefined.
    if np.sum(w * y) == 0 or np.sum(w * (1 - y)) == 0 or np.ptp(lp) < 1e-3:
        return float("nan"), float("nan")
    coef, _ = _newton(np.column_stack([np.ones(len(y)), lp]), y, w, np.zeros(len(y)), init=init)
    return float(coef[0]), float(coef[1])


def calibration_fisher(y, p) -> dict:
    """alpha and beta with model-based (Fisher information) standard errors.

    Used only where the match bootstrap would be too slow, such as the many conditions of
    the robustness grid; the main tables use bootstrap SEs (preregistration §5.2).
    """
    y = np.asarray(y, float)
    if y.sum() == 0 or (1 - y).sum() == 0:
        return {"alpha": np.nan, "alpha_se": np.nan, "beta": np.nan, "beta_se": np.nan}
    w, lp = np.ones(len(y)), logit(p)
    a, a_cov = _newton(np.ones((len(y), 1)), y, w, lp)
    b, b_cov = _newton(np.column_stack([np.ones(len(y)), lp]), y, w, np.zeros(len(y)))
    return {"alpha": float(a[0]), "alpha_se": float(np.sqrt(a_cov[0, 0])),
            "beta": float(b[1]), "beta_se": float(np.sqrt(b_cov[1, 1]))}


def per_competition_re(y, p, folds) -> dict:
    """Random-effects pooled alpha and beta over folds, using Fisher SEs (fast path)."""
    rows = [calibration_fisher(y[folds == f], p[folds == f]) for f in fold_order(folds)]
    df = pd.DataFrame(rows)
    out = {}
    for par in ("alpha", "beta"):
        re = random_effects(df[par], df[f"{par}_se"])
        out.update({f"re_{par}_mean": re["mean"], f"re_{par}_pi_lo": re["pi_lo"], f"re_{par}_pi_hi": re["pi_hi"],
                    f"re_{par}_tau2": re["tau2"]})
    return out


def wilson(k, n, z: float = 1.959964) -> tuple[np.ndarray, np.ndarray]:
    k, n = np.asarray(k, float), np.asarray(n, float)
    with np.errstate(invalid="ignore", divide="ignore"):
        phat = k / n
        denom = 1 + z**2 / n
        centre = (phat + z**2 / (2 * n)) / denom
        half = z * np.sqrt(phat * (1 - phat) / n + z**2 / (4 * n**2)) / denom
    return centre - half, centre + half


def reliability_table(y, p, bins: int = 10, quantile: bool = False) -> pd.DataFrame:
    """Mean prediction vs observed rate per bin, with Wilson 95% intervals."""
    y, p = np.asarray(y, float), np.asarray(p, float)
    if quantile:
        edges = np.unique(np.quantile(p, np.linspace(0, 1, bins + 1)))
    else:
        edges = np.linspace(0, 1, bins + 1)
    b = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, len(edges) - 2)
    df = pd.DataFrame({"bin": b, "p": p, "y": y}).groupby("bin").agg(
        mean_p=("p", "mean"), observed=("y", "mean"), n=("y", "size"), goals=("y", "sum"))
    df["lo"], df["hi"] = wilson(df["goals"], df["n"])
    df["bin_lo"], df["bin_hi"] = edges[df.index], edges[df.index + 1]
    return df.reset_index()


def ece(y, p, bins: int = 10) -> float:
    t = reliability_table(y, p, bins)
    return float(np.sum(t["n"] / t["n"].sum() * np.abs(t["mean_p"] - t["observed"])))


# ---------------------------------------------------------------- bootstrap

class MatchBootstrap:
    """Match counts for a bootstrap stratified by competition (or any strata).

    ``counts[b, m]`` is how often match m is drawn in replicate b; shot weights are the
    counts of their match. Resampling inside each stratum keeps the competition mix fixed,
    and restricting to one stratum gives a within-competition bootstrap.
    """

    def __init__(self, match_ids, strata, n_boot: int = N_BOOT, seed: int = config.SEED):
        match_ids = np.asarray(match_ids)
        self.matches, self.shot_match = np.unique(match_ids, return_inverse=True)
        m_stratum = pd.Series(np.asarray(strata)).groupby(self.shot_match).first().to_numpy()
        rng = np.random.default_rng(seed)
        self.counts = np.zeros((n_boot, len(self.matches)), dtype=np.int32)
        for s in pd.unique(m_stratum):
            cols = np.flatnonzero(m_stratum == s)
            self.counts[:, cols] = rng.multinomial(len(cols), np.full(len(cols), 1 / len(cols)), size=n_boot)
        self.n_boot = n_boot

    def shot_weights(self, b: int) -> np.ndarray:
        return self.counts[b, self.shot_match].astype(float)

    def sums(self, per_shot: np.ndarray) -> np.ndarray:
        """Replicate totals of a per-shot quantity: shape (n_boot,)."""
        per_match = np.bincount(self.shot_match, weights=per_shot, minlength=len(self.matches))
        return self.counts @ per_match

    def mean(self, per_shot: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
        """Replicate means of a per-shot quantity, optionally within a subset of shots."""
        m = np.ones(len(per_shot), bool) if mask is None else mask
        return self.sums(np.where(m, per_shot, 0.0)) / np.maximum(self.sums(m.astype(float)), 1e-12)


def percentile_ci(reps: np.ndarray, level: float = 0.95) -> tuple[float, float]:
    reps = reps[np.isfinite(reps)]
    if len(reps) == 0:
        return float("nan"), float("nan")
    a = (1 - level) / 2
    return float(np.quantile(reps, a)), float(np.quantile(reps, 1 - a))


def boot_metric(boot: MatchBootstrap, fn, y, p, mask=None, n: int | None = None) -> np.ndarray:
    """Replicates of a non-decomposable metric ``fn(y, p, w)`` over the first ``n`` replicates."""
    n = boot.n_boot if n is None else min(n, boot.n_boot)
    m = np.ones(len(y), bool) if mask is None else mask
    out = np.empty(n)
    for b in range(n):
        w = boot.shot_weights(b)[m]
        out[b] = fn(y[m], p[m], w) if w.sum() > 0 else np.nan
    return out


def boot_auc(boot: MatchBootstrap, y, p, mask=None, n: int | None = None) -> np.ndarray:
    """AUC replicates; the sort of ``p`` is shared, only the match weights change per replicate."""
    n = boot.n_boot if n is None else min(n, boot.n_boot)
    m = np.ones(len(y), bool) if mask is None else mask
    yy = np.asarray(y, bool)[m]
    u, inv = np.unique(np.asarray(p, float)[m], return_inverse=True)
    out = np.empty(n)
    for b in range(n):
        w = boot.shot_weights(b)[m]
        pos = np.bincount(inv, weights=w * yy, minlength=len(u))
        neg = np.bincount(inv, weights=w * ~yy, minlength=len(u))
        tp, tn = pos.sum(), neg.sum()
        out[b] = np.sum(pos * (np.cumsum(neg) - 0.5 * neg)) / (tp * tn) if tp > 0 and tn > 0 else np.nan
    return out


def squared_error(y, p):
    return (np.asarray(p, float) - y) ** 2


def log_error(y, p):
    p = clip(p)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def paired_difference(boot: MatchBootstrap, y, p_a, p_b, shots_a=None, shots_b=None, mask=None) -> dict:
    """Brier and log-loss of model a minus model b on the same shots, with match-bootstrap CIs."""
    if shots_a is not None and shots_b is not None and not np.array_equal(np.asarray(shots_a), np.asarray(shots_b)):
        raise ValueError("paired comparison needs both models scored on exactly the same shots, in the same order")
    m = np.ones(len(y), bool) if mask is None else mask
    out = {}
    for name, err in (("brier", squared_error), ("log_loss", log_error)):
        d = err(y, p_a) - err(y, p_b)
        reps = boot.mean(d, m)
        lo, hi = percentile_ci(reps)
        out[f"d_{name}"], out[f"d_{name}_lo"], out[f"d_{name}_hi"] = float(d[m].mean()), lo, hi
    return out


# ---------------------------------------------------------------- meta-analysis

def random_effects(theta, se) -> dict:
    """DerSimonian-Laird random-effects summary with a 95% prediction interval.

    The prediction interval (Higgins et al. 2009) is where the value for a *new* competition
    is expected to fall: mean +/- t(k-2) * sqrt(tau^2 + SE(mean)^2).
    """
    theta, se = np.asarray(theta, float), np.asarray(se, float)
    ok = np.isfinite(theta) & np.isfinite(se) & (se > 0)
    theta, se = theta[ok], se[ok]
    k = len(theta)
    if k < 3:
        return {"k": k, "mean": np.nan, "se": np.nan, "ci_lo": np.nan, "ci_hi": np.nan,
                "tau2": np.nan, "pi_lo": np.nan, "pi_hi": np.nan, "Q": np.nan, "I2": np.nan}
    w = 1 / se**2
    fe = np.sum(w * theta) / w.sum()
    q = float(np.sum(w * (theta - fe) ** 2))
    c = w.sum() - np.sum(w**2) / w.sum()
    tau2 = max(0.0, (q - (k - 1)) / c)
    ws = 1 / (se**2 + tau2)
    mean = float(np.sum(ws * theta) / ws.sum())
    se_mean = float(np.sqrt(1 / ws.sum()))
    t = stats.t.ppf(0.975, k - 2)
    half_pi = t * np.sqrt(tau2 + se_mean**2)
    return {
        "k": k, "mean": mean, "se": se_mean,
        "ci_lo": mean - 1.959964 * se_mean, "ci_hi": mean + 1.959964 * se_mean,
        "tau2": tau2, "pi_lo": mean - half_pi, "pi_hi": mean + half_pi,
        "Q": q, "I2": max(0.0, (q - (k - 1)) / q) if q > 0 else 0.0,
    }


# ---------------------------------------------------------------- per-group summaries

def calibration_with_ci(boot: MatchBootstrap, y, p, mask=None, n: int = N_BOOT_SLOW) -> dict:
    """alpha and beta with match-bootstrap percentile CIs and bootstrap SEs."""
    m = np.ones(len(y), bool) if mask is None else mask
    a = calibration_intercept(y[m], p[m])
    a0, b = calibration_slope(y[m], p[m])
    a_reps = boot_metric(boot, lambda yy, pp, ww: calibration_intercept(yy, pp, ww, init=a), y, p, m, n)
    b_reps = boot_metric(boot, lambda yy, pp, ww: calibration_slope(yy, pp, ww, init=[a0, b])[1], y, p, m, n)
    out = {"alpha": a, "beta": b}
    out["alpha_lo"], out["alpha_hi"] = percentile_ci(a_reps)
    out["beta_lo"], out["beta_hi"] = percentile_ci(b_reps)
    out["alpha_se"] = _boot_se(a_reps)
    out["beta_se"] = _boot_se(b_reps)
    return out


def _boot_se(reps: np.ndarray) -> float:
    reps = reps[np.isfinite(reps)]
    return float(np.std(reps, ddof=1)) if len(reps) >= 2 else float("nan")


def summarise(boot: MatchBootstrap, y, p, mask=None, slow: bool = True, auc_ci: bool = False) -> dict:
    """Every per-group number in the evaluation tables, with CIs (AUC's CI only if ``auc_ci``)."""
    m = np.ones(len(y), bool) if mask is None else mask
    yy, pp = y[m], p[m]
    out = {"n": int(m.sum()), "goals": int(yy.sum()), "xg": float(pp.sum())}
    for name, err in (("brier", squared_error), ("log_loss", log_error)):
        out[name] = float(err(yy, pp).mean())
        out[f"{name}_lo"], out[f"{name}_hi"] = percentile_ci(boot.mean(err(y, p), m))
    out["bss"] = brier_skill(yy, pp)
    out["goals_ratio"] = goals_ratio(yy, pp)
    out["goals_ratio_lo"], out["goals_ratio_hi"] = percentile_ci(
        boot.sums(np.where(m, p, 0.0)) / np.maximum(boot.sums(np.where(m, y, 0.0)), 1e-12))
    out["ece"] = ece(yy, pp)
    out["auc"] = auc(yy, pp)
    if auc_ci:
        out["auc_lo"], out["auc_hi"] = percentile_ci(boot_auc(boot, y, p, m, N_BOOT_SLOW))
    if slow:
        out.update(calibration_with_ci(boot, y, p, m))
    return out

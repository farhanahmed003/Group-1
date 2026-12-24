"""Synthetic postpartum cohort generator (stand-in for access-controlled administrative data).

The DGP encodes the Part 1 evidence gaps: G1 site shift/slope attenuation, G2 weaker subgroup
discrimination (larger unmeasured-risk variance), plus injectable subgroup shift and drift.
"""
from functools import lru_cache
import numpy as np
import pandas as pd
from scipy.optimize import brentq
from . import config as C
from .metrics import sigmoid


def _logit(p):
    return np.log(p / (1 - p))


def _features(n, rng):
    race = rng.choice(C.GROUPS, size=n, p=C.GROUP_P)
    z = rng.standard_normal(n)  # shared frailty -> correlated predictors
    X = np.zeros((n, len(C.FEATURES)), dtype=np.int8)
    for j, f in enumerate(C.FEATURES):
        if f == "medicaid":
            p = np.array([C.MEDICAID_P[g] for g in C.GROUPS])[np.searchsorted(C.GROUPS, race, sorter=None)] \
                if False else pd.Series(race).map(C.MEDICAID_P).to_numpy()
            X[:, j] = rng.random(n) < sigmoid(_logit(p) + 0.2 * z)
            continue
        mult = pd.Series(race).map(lambda g: C.PREV_MULT[g].get(f, 1.0)).to_numpy()
        p = np.clip(C.BASE_PREV[f] * mult, 1e-4, 0.95)
        X[:, j] = rng.random(n) < sigmoid(_logit(p) + C.FRAILTY_LOADING * z)
    rural = rng.random(n) < pd.Series(race).map(C.RURAL_P).to_numpy()
    return race, X, rural


def _linpred(X):
    return X.astype(float) @ C.REF_BETA


@lru_cache(maxsize=1)
def reference_intercept():
    """Intercept of the 'published' reference model: mean predicted risk = SOURCE_PHU at source."""
    _, X, _ = _features(200_000, np.random.default_rng(1))
    lp = _linpred(X)
    return float(brentq(lambda a: sigmoid(a + lp).mean() - C.SOURCE_PHU, -8, 2))


def _truth_logit(race, X, u, c, slope, group_off, extra):
    lp = _linpred(X)
    off = pd.Series(race).map(group_off).to_numpy()
    sl = np.full(len(race), slope)
    for g, sh in (extra or {}).items():
        m = race == g
        off = off + m * sh.get("offset", 0.0)
        sl = np.where(m, slope * sh.get("slope_mult", 1.0), sl)
    return c + sl * lp + off + u


@lru_cache(maxsize=8)
def _solve_site_intercept(site):
    rng = np.random.default_rng(2)
    race, X, _ = _features(200_000, rng)
    u = rng.standard_normal(len(race)) * pd.Series(race).map(C.LATENT_SD).to_numpy()
    if site == "source":
        f = lambda c: sigmoid(_truth_logit(race, X, u, c, 1.0, {g: 0 for g in C.GROUPS}, None)).mean() - C.SOURCE_PHU
    else:
        f = lambda c: sigmoid(_truth_logit(race, X, u, c, C.TARGET_SLOPE, C.TARGET_GROUP_OFFSET, None)).mean() - C.TARGET_PHU
    return float(brentq(f, -8, 3))


def generate(n, seed, site="target", subgroup_shift=None, drift=None, missing=None):
    """Return a DataFrame of n deliveries with predictors, groups, true risk and outcome.

    subgroup_shift: {"Black": {"offset": 0.5, "slope_mult": 0.6}} injects subgroup miscalibration.
    drift: {"outcome_offset": .., "slope_mult": .., "missing": {feature: rate}} injects drift.
    missing: {feature: rate} or a float applied to all predictors (MCAR) -> NaN.
    """
    rng = np.random.default_rng(seed)
    race, X, rural = _features(n, rng)
    u = rng.standard_normal(n) * pd.Series(race).map(C.LATENT_SD).to_numpy()
    c = _solve_site_intercept(site)
    slope = 1.0 if site == "source" else C.TARGET_SLOPE
    goff = {g: 0 for g in C.GROUPS} if site == "source" else C.TARGET_GROUP_OFFSET
    extra = dict(subgroup_shift or {})
    drift = drift or {}
    c = c + drift.get("outcome_offset", 0.0)
    slope = slope * drift.get("slope_mult", 1.0)
    p = sigmoid(_truth_logit(race, X, u, c, slope, goff, extra))
    y = (rng.random(n) < p).astype(np.int8)
    df = pd.DataFrame(X.astype(float), columns=C.FEATURES)
    df.insert(0, "patient_id", [f"P{seed}-{i:07d}" for i in range(n)])
    df["race_group"] = race
    df["rural"] = rural.astype(int)
    df["p_true"] = p
    df["phu"] = y
    miss = dict(drift.get("missing", {}))
    if isinstance(missing, (int, float)) and missing:
        miss.update({f: float(missing) for f in C.FEATURES})
    elif isinstance(missing, dict):
        miss.update(missing)
    for f, r in miss.items():
        df.loc[rng.random(n) < r, f] = np.nan
    return df

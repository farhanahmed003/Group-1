"""Intercept-first local recalibration with cross-validated acceptance (FR-03, MR-01)."""
import numpy as np
from . import config as C
from .metrics import logit_fit, calibration
from .model import RiskModel


def _fit(ref, X, y, level):
    """Fit the selected recalibration method.
    Intercept adjustment preserves existing coefficients.
    Logistic recalibration adjusts intercept and slope.
    Full refitting uses ridge regularisation.
    """
    lp = X @ ref.beta + ref.intercept
    if level == "intercept":
        w, cov = logit_fit(np.empty((len(y), 0)), y, offset=lp)
        return RiskModel(ref.beta.copy(), ref.intercept + w[0], "intercept", ref.beta.copy(), ref.intercept, w, cov)
    if level == "logistic":
        w, cov = logit_fit(lp[:, None], y)
        return RiskModel(ref.beta * w[1], w[0] + w[1] * ref.intercept, "logistic", ref.beta.copy(),
                         ref.intercept, w, cov)
    w, cov = logit_fit(X, y, l2=C.TH["ridge"])
    return RiskModel(w[1:], w[0], "refit", ref.beta.copy(), ref.intercept, w, cov)


def recalibrate(ref, df, y, seed=0, th=None):
    """Try intercept -> intercept+slope -> coefficient refit; accept the simplest candidate whose
    out-of-fold calibration meets FR-03 (slope 0.9-1.1, |intercept| <= 0.05). The data passed in
    must be disjoint from gate and test data (leakage control)."""
    th = th or C.TH
    X = ref.X(df); y = np.asarray(y, float); n = len(y)
    folds = np.random.default_rng(seed).permutation(n) % th["cv_folds"]
    report = {}
    chosen, best = None, None
    for level in ("intercept", "logistic", "refit"):
        oof = np.zeros(n)
        for k in range(th["cv_folds"]):
            tr, te = folds != k, folds == k
            m = _fit(ref, X[tr], y[tr], level)
            oof[te] = m.logit(X[te])
        s, c = calibration(y, oof)
        ok = th["slope_lo"] <= s <= th["slope_hi"] and abs(c) <= th["intercept_abs"]
        report[level] = dict(cv_slope=s, cv_citl=c, accepted=bool(ok))
        if best is None or abs(s - 1) + abs(c) < best[0]:
            best = (abs(s - 1) + abs(c), level)
        if ok and chosen is None:
            chosen = level
            break
    level = chosen or best[1]
    model = _fit(ref, X, y, level)
    model.meta = dict(update_level=level, criteria_met=chosen is not None, cv=report, n_recal=int(n), seed=seed)
    return model, report

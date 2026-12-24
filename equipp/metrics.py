"""Statistical helpers: IRLS logistic fit, calibration slope/intercept, AUC, bootstrap CIs."""
import numpy as np
from sklearn.metrics import roc_auc_score


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -35, 35)))


def logit_fit(X, y, offset=None, l2=0.0, max_iter=50, tol=1e-9):
    """Newton/IRLS logistic regression with optional offset and ridge (intercept unpenalised).
    Returns (coef incl. intercept first, covariance matrix of coef)."""
    X = np.asarray(X, float).reshape(len(y), -1)
    n, p = X.shape
    Xd = np.column_stack([np.ones(n), X])
    off = np.zeros(n) if offset is None else np.asarray(offset, float)
    w = np.zeros(p + 1)
    pen = np.full(p + 1, float(l2)); pen[0] = 0.0
    for _ in range(max_iter):
        mu = sigmoid(Xd @ w + off)
        W = mu * (1 - mu)
        g = Xd.T @ (y - mu) - pen * w
        H = (Xd * W[:, None]).T @ Xd + np.diag(pen) + 1e-10 * np.eye(p + 1)
        step = np.linalg.solve(H, g)
        w += step
        if np.max(np.abs(step)) < tol:
            break
    return w, np.linalg.inv(H)


def calibration(y, logit):
    """Calibration slope (y ~ logit) and calibration-in-the-large intercept (offset model)."""
    y = np.asarray(y, float); logit = np.asarray(logit, float)
    slope = logit_fit(logit[:, None], y)[0][1]
    citl = logit_fit(np.empty((len(y), 0)), y, offset=logit)[0][0]
    return float(slope), float(citl)


def calibration_se(y, logit):
    """Calibration slope with its Wald standard error."""
    w, cov = logit_fit(np.asarray(logit, float)[:, None], np.asarray(y, float))
    return float(w[1]), float(np.sqrt(cov[1, 1]))


def auc_se(a, n1, n0):
    """Hanley-McNeil standard error of an AUC."""
    q1, q2 = a / (2 - a), 2 * a * a / (1 + a)
    return float(np.sqrt((a * (1 - a) + (n1 - 1) * (q1 - a * a) + (n0 - 1) * (q2 - a * a)) / (n1 * n0)))


def auc(y, score):
    y = np.asarray(y)
    if y.min() == y.max():
        return float("nan")
    return float(roc_auc_score(y, score))


def bootstrap_ci(y, logit, n_boot, rng, stats=("slope", "citl", "auc")):
    """Percentile 95% bootstrap CIs for calibration slope, intercept and AUC."""
    y = np.asarray(y); logit = np.asarray(logit); n = len(y)
    out = {k: [] for k in stats}
    for _ in range(n_boot):
        i = rng.integers(0, n, n)
        s, c = calibration(y[i], logit[i])
        out["slope"].append(s); out["citl"].append(c); out["auc"].append(auc(y[i], logit[i]))
    return {k: (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))) for k, v in out.items()}


def summarise(y, logit, n_boot=0, rng=None):
    s, c = calibration(y, logit)
    r = dict(n=int(len(y)), events=int(np.sum(y)), slope=s, citl=c, auc=auc(y, logit),
             brier=float(np.mean((sigmoid(logit) - y) ** 2)),
             mean_pred=float(np.mean(sigmoid(logit))), observed=float(np.mean(y)))
    if n_boot:
        r["ci"] = bootstrap_ci(y, logit, n_boot, rng or np.random.default_rng(0))
    return r

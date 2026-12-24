"""Subgroup calibration/discrimination gate that must pass before scores are released (MR-02)."""
import numpy as np
import pandas as pd
from . import config as C
from .metrics import calibration, auc, calibration_se, auc_se


def subgroup_masks(df):
    m = {"overall": np.ones(len(df), bool)}
    for g in sorted(df["race_group"].unique()):
        m[f"race={g}"] = (df["race_group"] == g).to_numpy()
    m["rural=1"] = (df["rural"] == 1).to_numpy(); m["rural=0"] = (df["rural"] == 0).to_numpy()
    m["medicaid=1"] = (df["medicaid"] == 1).to_numpy(); m["medicaid=0"] = (df["medicaid"] == 0).to_numpy()
    return m


def evaluate_gate(df, y, logit, th=None):
    """Return (table, decision). Groups with n < grp_min_n are INSUFFICIENT_DATA (not passing,
    non-blocking, routed to governance review). Any FAIL blocks release; UNCERTAIN (point estimate outside the band but CI overlaps it) is routed to review."""
    th = th or C.TH
    y = np.asarray(y); logit = np.asarray(logit)
    rows = []
    for name, m in subgroup_masks(df).items():
        n = int(m.sum())
        if n < th["grp_min_n"] or y[m].sum() < 5:
            rows.append(dict(group=name, n=n, events=int(y[m].sum()), slope=np.nan, citl=np.nan, auc=np.nan,
                             status="INSUFFICIENT_DATA")); continue
        s, se = calibration_se(y[m], logit[m]); _, c = calibration(y[m], logit[m]); a = auc(y[m], logit[m])
        ase = auc_se(a, int(y[m].sum()), int((1 - y[m]).sum()))
        if name == "overall":
            lo, hi, amin = th["slope_lo"], th["slope_hi"], th["auc_min"]
            ok = lo <= s <= hi and abs(c) <= th["intercept_abs"] and a >= amin
        else:
            lo, hi, amin = th["grp_slope_lo"], th["grp_slope_hi"], th["grp_auc_min"]
            ok = lo <= s <= hi and a >= amin
        if ok:
            status = "PASS"
        elif th.get("gate_rule", "ci") == "point":
            status = "FAIL"
        else:  # CI rule: FAIL only when the evidence excludes the acceptance band
            clear = (s + 1.96 * se < lo) or (s - 1.96 * se > hi) or (a + 1.96 * ase < amin)
            status = "FAIL" if clear else "UNCERTAIN"
        rows.append(dict(group=name, n=n, events=int(y[m].sum()), slope=s, slope_se=se, citl=c, auc=a, status=status))
    t = pd.DataFrame(rows)
    if (t.status == "FAIL").any():
        decision = "BLOCK"
    elif t.status.isin(["INSUFFICIENT_DATA", "UNCERTAIN"]).any():
        decision = "RELEASE_WITH_REVIEW"
    else:
        decision = "RELEASE"
    return t, decision

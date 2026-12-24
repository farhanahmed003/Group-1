"""Monthly monitoring of data, model, subgroup and workflow measures with thresholds (NFR-04)."""
import numpy as np
from . import config as C
from .metrics import calibration, auc
from .gates import subgroup_masks

ACTIONS = {
    "missingness": "notify data steward; quarantine review; check coding change",
    "schema_failures": "notify data steward; hold affected feed",
    "score_shift": "investigate covariate/prior shift; trigger recalibration review",
    "calibration_slope": "trigger recalibration review; governance notified",
    "calibration_intercept": "trigger recalibration review; governance notified",
    "subgroup_auc": "re-run subgroup gate; freeze model if gate fails",
    "volume_ratio": "review capacity setting with obstetric lead",
    "override_rate": "clinical review of explanations and thresholds",
    "workload": "review navigator staffing",
}


def month_metrics(res, ingest_stats, ref_mean_score, capacity, overrides=None, mon=None, window=None):
    """res: scored batch with columns phu (outcome, available after 30 days), logit, score, flag,
    race_group, rural, medicaid."""
    mon = mon or C.MON
    y = res["phu"].to_numpy(); lg = res["logit"].to_numpy()
    slope, citl = calibration(y, lg)
    sub = {}
    w = window if window is not None else res  # subgroup AUC may use a rolling multi-month window
    yw = w["phu"].to_numpy(); lw = w["logit"].to_numpy()
    for name, m in subgroup_masks(w).items():
        if name != "overall" and m.sum() >= mon["min_group_n"] and yw[m].sum() >= 5:
            sub[name] = auc(yw[m], lw[m])
    return dict(
        missingness=ingest_stats["missing_rate_max"], schema_failures=ingest_stats["schema_fail_rate"],
        score_shift=abs(res["score"].mean() - ref_mean_score) / ref_mean_score,
        calibration_slope=slope, calibration_intercept=citl,
        subgroup_auc=min(sub.values()) if sub else np.nan, subgroup_auc_detail=sub,
        volume_ratio=float(res["flag"].sum()) / max(1.0, capacity * len(res)),
        override_rate=float(overrides) if overrides is not None else np.nan,
        workload=float(res["flag"].sum()) / mon["navigators"])


def check(m, mon=None):
    mon = mon or C.MON
    rules = dict(
        missingness=lambda v: v > mon["missing_max"], schema_failures=lambda v: v > mon["schema_fail_max"],
        score_shift=lambda v: v > mon["score_shift_max"],
        calibration_slope=lambda v: not (mon["slope_lo"] <= v <= mon["slope_hi"]),
        calibration_intercept=lambda v: abs(v) > mon["citl_abs"],
        subgroup_auc=lambda v: v < mon["subgroup_auc_min"],
        volume_ratio=lambda v: not (mon["volume_ratio_lo"] <= v <= mon["volume_ratio_hi"]),
        override_rate=lambda v: v > mon["override_max"],
        workload=lambda v: v > mon["flags_per_navigator_month"])
    alerts = []
    for k, bad in rules.items():
        v = m.get(k)
        if v is not None and not (isinstance(v, float) and np.isnan(v)) and bad(v):
            alerts.append(dict(metric=k, value=float(v), action=ACTIONS[k]))
    return alerts

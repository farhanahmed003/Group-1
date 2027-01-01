"""Discharge-record ingestion: schema validation, quarantine with reasons, imputation (FR-01)."""
import numpy as np
import pandas as pd
from . import config as C

REQUIRED = ["patient_id", *C.FEATURES]


class SchemaError(ValueError):
    pass


def ingest(df):
    """Return (valid_df, quarantine_df, stats). Missing predictors (NaN) are legal and imputed as
    'not recorded' (0) downstream; invalid codes, missing/duplicate ids are quarantined."""
    miss_cols = [c for c in REQUIRED if c not in df.columns]
    if miss_cols:
        raise SchemaError(f"missing required columns: {miss_cols}")
    df = df.copy()
    reasons = pd.Series("", index=df.index, dtype=object)

    def add(mask, text):
        reasons[mask] = reasons[mask].where(reasons[mask] == "", reasons[mask] + ";") + text

    pid = df["patient_id"]
    add(pid.isna() | (pid.astype(str).str.strip() == ""), "missing_id")
    add(pid.notna() & pid.duplicated(keep="first"), "duplicate_id")
    for f in C.FEATURES:
        v = pd.to_numeric(df[f], errors="coerce")
        bad = (df[f].notna() & v.isna()) | (v.notna() & ~v.isin([0, 1]))
        add(bad, f"invalid_{f}")
        df[f] = v
    if "race_group" in df:
        add(df["race_group"].notna() & ~df["race_group"].isin(C.GROUPS), "invalid_race_group")
    bad = reasons != ""
    q = df[bad].assign(reason=reasons[bad])
    valid = df[~bad].copy()
    miss = valid[C.FEATURES].isna().mean()
    stats = dict(n_in=int(len(df)), n_valid=int(len(valid)), n_quarantined=int(bad.sum()),
                 pass_rate=float(len(valid) / max(1, len(df))), schema_fail_rate=float(bad.mean()),
                 missing_rate_max=float(miss.max()) if len(valid) else 0.0,
                 missing_rate_mean=float(miss.mean()) if len(valid) else 0.0)
    return valid, q, stats


def impute(df):
    """Replace missing predictor values with 0.0,
    representing 'not recorded', without modifying
    the original input DataFrame."""
    out = df.copy(); out[C.FEATURES] = out[C.FEATURES].fillna(0.0)
    return out
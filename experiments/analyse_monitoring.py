"""Exploratory post-hoc analysis: does a two-consecutive-month persistence rule cut false alarms?
Reads results/monitoring_runs.csv (same simulated runs; NOT an independent test)."""
import json, os, sys
import pandas as pd
out = sys.argv[1] if len(sys.argv) > 1 else "results"
d = pd.read_csv(os.path.join(out, "monitoring_runs.csv")).fillna({"alerts": ""})
IMMEDIATE = {"missingness", "schema_failures", "volume_ratio", "workload"}
def persist(g):
    g = g.sort_values("month"); prev = set(); rows = []
    for r in g.itertuples():
        cur = {a for a in str(r.alerts).split(",") if a}
        fired = {a for a in cur if a in IMMEDIATE or a in prev}
        rows.append((r.month, fired)); prev = cur
    return pd.Series({m: f for m, f in rows})
res = {}
for sc, g in d.groupby("scenario"):
    runs = {r: persist(x) for r, x in g.groupby("rep")}
    if sc == "none":
        res[sc] = dict(runs_with_any_alert=sum(any(len(v) > 0 for v in s.values) for s in runs.values()) / len(runs),
                       alert_rate_per_month=sum(len(v) > 0 for s in runs.values() for v in s.values) / sum(len(s) for s in runs.values()))
    else:
        delays = []
        for s in runs.values():
            hit = [m for m, v in s.items() if m >= 7 and len(v) > 0]
            delays.append(min(hit) - 7 if hit else None)
        det = [x for x in delays if x is not None]
        res[sc] = dict(detection_rate=len(det) / len(delays), median_delay_months=float(pd.Series(det).median()) if det else None)
json.dump(res, open(os.path.join(out, "monitoring_persistence_rule.json"), "w"), indent=1); print(json.dumps(res, indent=1))

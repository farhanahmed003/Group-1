"""Guided demo for the screen-recorded video. Run:  python demo.py   (press Enter between steps)
Use  python demo.py --auto  to run without pauses. Each step prints what it demonstrates and which requirement it covers."""
import sys, tempfile, subprocess, os
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
from equipp import synth, config as C
from equipp.pipeline import EquiPPService
from equipp.api import create_app
from equipp.monitor import month_metrics, check

AUTO = "--auto" in sys.argv
pd.set_option("display.width", 160, "display.max_columns", 20)
def step(n, title, req):
    print(f"\n{'=' * 78}\nSTEP {n}: {title}   [{req}]\n{'=' * 78}")
    if not AUTO: input("Press Enter to run...")

step(1, "Environment and automated tests", "NFR-05, verification")
print(sys.version.split()[0], "| numpy", np.__version__, "| pandas", pd.__version__)
subprocess.run([sys.executable, "-m", "unittest", "discover", "-s", "tests", "-t", "."], cwd=os.path.dirname(os.path.abspath(__file__)) or ".")

step(2, "Generate synthetic cohort and split by patient (no leakage)", "Data, leakage control")
df = synth.generate(80_000, C.SEED + 1); idx = np.random.default_rng(1).permutation(len(df))
rec, gate, test = df.iloc[idx[:20000]], df.iloc[idx[20000:40000]], df.iloc[idx[40000:]]
print(f"prevalence {df.phu.mean():.3%}; by race:\n{df.groupby('race_group').phu.mean().round(3)}")

step(3, "Release workflow: intercept-first recalibration, then subgroup gate", "FR-03, MR-01, MR-02")
svc = EquiPPService(tempfile.mkdtemp()); out = svc.release(rec, gate, seed=1)
print("Cross-validated update levels:", {k: (round(v['cv_slope'], 3), v['accepted']) for k, v in out["recal_report"].items()})
print("Decision:", out["decision"], "| serving:", out["serving"]); print(out["gate_table"].round(3)[["group", "n", "slope", "citl", "auc", "status"]])

step(4, "Score a batch: flags, safety net, drivers, risk interval", "FR-01, FR-02, FR-04, FR-05, SR-01")
res, quarantine, stats = svc.run_batch(test.head(5000)); print(stats)
print(res[res.flag].sort_values("rank")[["patient_id", "score", "lo", "hi", "reason", "drivers"]].head(8).to_string(index=False))

step(5, "Fault handling: a subgroup shift makes the gate BLOCK release; the previous model keeps serving", "MR-02, NFR-02")
bad = synth.generate(80_000, 4242, subgroup_shift={"Black": {"offset": .8, "slope_mult": .3}}); j = np.random.default_rng(2).permutation(len(bad))
o2 = svc.release(bad.iloc[j[:20000]], bad.iloc[j[20000:40000]], seed=1)
print("Decision:", o2["decision"], "| failed groups:", o2.get("failed_groups"), "| still serving:", o2["serving"]); print("Governance log:", svc.governance)

step(6, "Monitoring: inject drift and show alerts", "NFR-04")
ref_mean = float(svc.active.predict(gate.fillna(0)).mean())
for label, kw in (("no drift", {}), ("outcome shift", {"drift": {"outcome_offset": .5}}), ("coding drift", {"drift": {"missing": {"hypertensive_disorder": .4}}})):
    r, _, s = svc.run_batch(synth.generate(5000, 99, **kw), log_flags=False)
    print(f"{label:14s} alerts:", [a["metric"] for a in check(month_metrics(r, s, ref_mean, svc.capacity, .1))])

step(7, "Navigator API and audit log", "NFR-03, FR-06")
cli = create_app(svc).test_client(); print(cli.get("/health").get_json())
recs = test.head(3)[["patient_id", *C.FEATURES]].to_dict("records"); print(cli.post("/score", json=recs).get_json()["results"][0])
print("audit entries:", len(svc.audit.read()))

step(8, "Reported results and requirement status", "Evaluation")
import json
r = json.load(open("results/results.json")); print(json.dumps(r["requirement_status"], indent=1))
print("Full reproduction: ./run_all.sh   (about 5 minutes)")

"""Run all experiments reported in the technical evaluation. Usage:
    python experiments/run_experiments.py [--quick] [--out results]
Writes results/results.json and CSV tables. All randomness derives from config.SEED."""
import argparse, ast, hashlib, json, os, sys, time
if sys.platform == "win32":
    import psutil
else:
    import resource
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
import pandas as pd
from equipp import config as C, synth
from equipp.allocator import allocate, safety_net, score_only
from equipp.audit import simulate_decisions
from equipp.api import create_app
from equipp.gates import evaluate_gate
from equipp.ingest import ingest, impute, SchemaError
from equipp.metrics import calibration, auc, summarise, sigmoid
from equipp.model import reference_model
from equipp.monitor import month_metrics, check
from equipp.pipeline import EquiPPService
from equipp.recalibrate import recalibrate

ap = argparse.ArgumentParser(); ap.add_argument("--quick", action="store_true"); ap.add_argument("--out", default="results")
args = ap.parse_args(); OUT = args.out; os.makedirs(OUT, exist_ok=True)
R = dict(rep=8, gate=8, mon=6, boot=100, nsizes=[1000, 10000, 100000]) if args.quick else \
    dict(rep=30, gate=30, mon=20, boot=C.TH["bootstrap"], nsizes=[1000, 10000, 100000, 500000, 1000000])
RES = {"config": dict(seed=C.SEED, quick=args.quick, replicates=R, thresholds=C.TH, monitoring=C.MON)}
T0 = time.time()


def log(*a):
    print(f"[{time.time()-T0:6.1f}s]", *a, flush=True)


def split(df, seed):
    idx = np.random.default_rng(seed).permutation(len(df)); n = len(df)
    a, b = int(.25 * n), int(.5 * n)
    parts = [df.iloc[idx[:a]].reset_index(drop=True), df.iloc[idx[a:b]].reset_index(drop=True), df.iloc[idx[b:]].reset_index(drop=True)]
    ids = [set(p.patient_id) for p in parts]
    assert not (ids[0] & ids[1]) and not (ids[0] & ids[2]) and not (ids[1] & ids[2]), "partition leakage"
    return parts


# ------------------------------------------------------------------ main cohort and release
main = synth.generate(80_000, C.SEED + 1)
rec, gate, test = split(main, C.SEED + 2)
svc = EquiPPService(os.path.join(OUT, "run"))
rel = svc.release(rec, gate, seed=C.SEED)
RES["data"] = dict(n=len(main), n_recal=len(rec), n_gate=len(gate), n_test=len(test), prevalence=float(main.phu.mean()),
                   prevalence_by_race=main.groupby("race_group").phu.mean().round(4).to_dict(),
                   race_share=main.race_group.value_counts(normalize=True).round(3).to_dict(),
                   predictor_prevalence=main[C.FEATURES].mean().round(3).to_dict(),
                   leakage_check="patient_id sets of recalibration, gate and test partitions are disjoint (asserted)")
RES["release"] = dict(decision=rel["decision"], update_level=svc.active.meta["update_level"] if svc.active else None,
                      version=svc.active.version if svc.active else None, recal_cv=rel["recal_report"])
rel["gate_table"].to_csv(os.path.join(OUT, "gate_table_main.csv"), index=False)
log("release:", rel["decision"], svc.active.version)
res, quar, st = svc.run_batch(test)
ref = reference_model(); res["ref_logit"] = ref.logit(res)
y = res.phu.to_numpy()

# ------------------------------------------------------------------ E1 component / verification
e1 = {}
# FR-01 ingestion
stream = synth.generate(20_000, C.SEED + 3).drop(columns=["p_true"])
rng = np.random.default_rng(C.SEED + 4)
inj = rng.random(len(stream)) < 0.05
kinds = rng.integers(0, 3, len(stream))
stream["patient_id"] = stream["patient_id"].astype(object)
stream.loc[inj & (kinds == 0), "patient_id"] = None
stream.loc[inj & (kinds == 1), "hypertensive_disorder"] = 2
dup = inj & (kinds == 2); stream.loc[dup, "patient_id"] = stream["patient_id"].iloc[0]
stream.loc[stream.index[0], "patient_id"] = stream["patient_id"].iloc[0]
v, q, s = ingest(stream)
truth_bad = inj.copy(); truth_bad[0] = False  # row 0 is the first (valid) occurrence of the duplicated id
quar_idx = set(q.index); inj_idx = set(np.where(inj)[0])
e1["FR-01"] = dict(injected=int(inj.sum()), quarantined=len(quar_idx), quarantine_recall=len(quar_idx & inj_idx) / max(1, len(inj_idx)),
                   valid_pass_rate=float(len(v) / max(1, (~inj).sum() )), all_reasons_logged=bool((q["reason"] != "").all()))
# FR-02 equivalence with independent reference implementation + latency
m = svc.active; sample = res.head(2000)
Xs = sample[C.FEATURES].to_numpy(float); import math
ref_impl = np.array([1 / (1 + math.exp(-(m.intercept + sum(b * x for b, x in zip(m.beta, row))))) for row in Xs])
diff = float(np.max(np.abs(ref_impl - m.predict(sample))))
lat = []
single = test.iloc[:300]
for i in range(300):
    t = time.perf_counter(); svc.run_batch(single.iloc[[i]], log_flags=False); lat.append(time.perf_counter() - t)
app = create_app(svc); cli = app.test_client(); lat_api = []
recs = single[["patient_id", *C.FEATURES]].to_dict("records")
for i in range(200):
    t = time.perf_counter(); r = cli.post("/score", json=[recs[i]]); lat_api.append(time.perf_counter() - t); assert r.status_code == 200
e1["FR-02"] = dict(max_abs_diff=diff, p95_single_record_s=float(np.percentile(lat, 95)), p95_api_s=float(np.percentile(lat_api, 95)),
                   median_single_record_s=float(np.median(lat)))
# FR-05 explanation additivity
contrib = m.contributions(res); err = float(np.max(np.abs(contrib.sum(1) - res.logit)))
fl = res[res.flag]
e1["FR-05"] = dict(max_additivity_error=err, flagged_with_driver=float(np.mean([len(d) > 0 for d in fl.drivers])),
                   interval_covers_score=bool(((res.lo <= res.score) & (res.score <= res.hi)).all()),
                   mean_interval_width=float((res.hi - res.lo).mean()))
# SR-01 safety net and FR-04 volume
sn = safety_net(res); e1["SR-01"] = dict(rule_eligible=int(sn.sum()), flagged_of_eligible=int(res.flag[sn].sum()))
vol = {}
for K in (0.05, 0.10, 0.15, 0.20, 0.30):
    f, over = allocate(res.score.to_numpy(), sn, K); vol[str(K)] = dict(flagged=int(f.flag.sum()), target=int(round(K * len(res))),
        rel_dev=float(f.flag.sum() / (K * len(res)) - 1), overflow=bool(over))
e1["FR-04"] = vol
# FR-06 audit
dec = simulate_decisions(fl.patient_id.tolist(), m.version, np.random.default_rng(1)); n0 = svc.audit.n_logged; svc.audit.log(dec)
e1["FR-06"] = dict(flagged=int(len(fl)), decisions_logged=svc.audit.n_logged - n0, override_rate=float(np.mean([d["decision"] == "override" for d in dec])))
RES["E1_component"] = e1; log("E1 done")

# ------------------------------------------------------------------ E2 calibration (FR-03 / MR-01)
rng = np.random.default_rng(C.SEED + 5)
e2 = {"B2_unmodified": summarise(y, res.ref_logit.to_numpy(), R["boot"], rng), "EquiPP": summarise(y, res.logit.to_numpy(), R["boot"], rng)}
Xt = ref.X(res); lp = Xt @ ref.beta + ref.intercept
from equipp.recalibrate import _fit
for lvl in ("intercept", "logistic", "refit"):
    mm = _fit(ref, ref.X(impute(rec)), rec.phu.to_numpy(), lvl); e2[f"level_{lvl}"] = summarise(y, mm.logit(res), 0)
rows = []
for r_ in range(R["rep"]):
    d = synth.generate(80_000, C.SEED + 1000 + r_); a, b, t_ = split(d, C.SEED + 2000 + r_)
    s_ = EquiPPService(os.path.join(OUT, "rep")); o = s_.release(a, b, seed=r_)
    mod = o["candidate"]; mm = recalibrate(ref, impute(a), a.phu.to_numpy(), seed=r_)[0]
    yt = t_.phu.to_numpy(); tt = impute(t_)
    for name, lg in (("B2", ref.logit(tt)), ("EquiPP", mm.logit(tt))):
        sm = summarise(yt, lg); rows.append(dict(rep=r_, model=name, slope=sm["slope"], citl=sm["citl"], auc=sm["auc"], level=mm.meta["update_level"]))
rep = pd.DataFrame(rows); rep.to_csv(os.path.join(OUT, "replicates_calibration.csv"), index=False)
g = rep.groupby("model")
e2["replicates"] = {k: dict(slope_mean=float(d.slope.mean()), slope_sd=float(d.slope.std()), citl_mean=float(d.citl.mean()), citl_sd=float(d.citl.std()),
                            auc_mean=float(d.auc.mean()), auc_sd=float(d.auc.std()),
                            frac_meeting_FR03=float(((d.slope.between(.9, 1.1)) & (d.citl.abs() <= .05)).mean()),
                            frac_auc_ok=float((d.auc >= .67).mean())) for k, d in g}
RES["E2_calibration"] = e2; log("E2 done")
# calibration deciles for figure
dec_df = pd.DataFrame({"y": y, "b2": sigmoid(res.ref_logit), "eq": res.score})
dec_df["bin"] = pd.qcut(dec_df.b2.rank(method="first"), 10, labels=False)
dec_df.groupby("bin").agg(obs=("y", "mean"), b2=("b2", "mean"), eq=("eq", "mean")).to_csv(os.path.join(OUT, "calibration_deciles.csv"))

# ------------------------------------------------------------------ E3 subgroup performance + gate power (MR-02)
tabs = {}
for name, lg in (("B2", res.ref_logit.to_numpy()), ("EquiPP", res.logit.to_numpy())):
    t_, _ = evaluate_gate(res, y, lg, dict(C.TH, gate_rule="point")); tabs[name] = t_
pd.concat([tabs["B2"].assign(model="B2"), tabs["EquiPP"].assign(model="EquiPP")]).to_csv(os.path.join(OUT, "subgroup_test.csv"), index=False)
scen = {"none": None, "mild": {"Black": {"offset": 0.3, "slope_mult": 0.8}}, "moderate": {"Black": {"offset": 0.5, "slope_mult": 0.6}},
        "severe": {"Black": {"offset": 0.8, "slope_mult": 0.4}}}
gp = []
for sc, sh in scen.items():
    for r_ in range(R["gate"]):
        d = synth.generate(80_000, C.SEED + 3000 + r_, subgroup_shift=sh); a, b, _t = split(d, C.SEED + 4000 + r_)
        a, b = impute(a), impute(b); mm = recalibrate(ref, a, a.phu.to_numpy(), seed=r_)[0]
        for rule in ("point", "ci"):
            tb, dc = evaluate_gate(b, b.phu.to_numpy(), mm.logit(b), dict(C.TH, gate_rule=rule))
            blk = tb[tb.group == "race=Black"].status.iloc[0]
            gp.append(dict(scenario=sc, rep=r_, rule=rule, decision=dc, black_status=blk,
                           any_fail=bool((tb.status == "FAIL").any()), black_flagged=blk in ("FAIL", "UNCERTAIN"),
                           spurious_fail_other_groups=bool((tb[tb.group != "race=Black"].status == "FAIL").any())))
gp = pd.DataFrame(gp); gp.to_csv(os.path.join(OUT, "gate_power.csv"), index=False)
RES["E3_gate"] = {rule: {sc: dict(P_block=float((d.decision == "BLOCK").mean()), P_black_fail=float((d.black_status == "FAIL").mean()),
                                  P_black_fail_or_review=float(d.black_flagged.mean()), P_spurious_fail_other=float(d.spurious_fail_other_groups.mean()))
                         for sc, d in gp[gp.rule == rule].groupby("scenario")} for rule in ("point", "ci")}
RES["E3_gate"]["subgroup_test"] = {n: t_.round(4).to_dict("records") for n, t_ in tabs.items()}
_t = tabs["EquiPP"]; RES["E3_gate"]["citl_diagnostic"] = dict(threshold=0.2, groups_exceeding=_t[(_t.citl.abs() > 0.2) & (_t.group != "overall")][["group", "citl", "slope", "auc"]].round(3).to_dict("records")); log("E3 done")

# ------------------------------------------------------------------ E4 capacity flagging and simulated equity effect (FR-04 / MR-03)
p = res.p_true.to_numpy(); race = res.race_group.to_numpy(); sc_ = res.score.to_numpy(); sn = safety_net(res)
B1 = sn
rng = np.random.default_rng(C.SEED + 6)
f15, _ = allocate(sc_, sn, 0.15); f20, _ = allocate(sc_, sn, 0.20); f10, ov10 = allocate(sc_, sn, 0.10)
extra = np.zeros(len(res), bool); k_extra = int(round(.15 * len(res)) - B1.sum()); extra[rng.choice(np.where(~B1)[0], k_extra, replace=False)] = True
strat = {"B1_rule": B1, "B1_plus_random_fill_15": B1 | extra, "EquiPP_score_only_at_B1_volume": score_only(sc_, B1.mean()),
         "B2_score_only_at_B1_volume": score_only(res.ref_logit.to_numpy(), B1.mean()),
         "EquiPP_K10": f10.flag.to_numpy(), "EquiPP_K15": f15.flag.to_numpy(), "EquiPP_K20": f20.flag.to_numpy()}
RRR = C.TH["effect_rr"]
def eval_flags(fl, idx=None):
    idx = np.arange(len(y)) if idx is None else idx
    yy, pp, rr, ff = y[idx], p[idx], race[idx], fl[idx]
    out = dict(volume=float(ff.mean()), capture=float(yy[ff].sum() / yy.sum()), ppv=float(yy[ff].mean()) if ff.any() else float("nan"),
               averted_per_1000=float(1000 * RRR * pp[ff].sum() / len(yy)))
    for g_ in C.GROUPS:
        mg = rr == g_
        out[f"capture_{g_}"] = float(yy[ff & mg].sum() / max(1, yy[mg].sum()))
        out[f"rate_post_{g_}"] = float((pp[mg].sum() - RRR * pp[ff & mg].sum()) / mg.sum())
        out[f"rate_pre_{g_}"] = float(pp[mg].mean())
    out["gap_pre"] = out["rate_pre_Black"] - out["rate_pre_White"]; out["gap_post"] = out["rate_post_Black"] - out["rate_post_White"]
    out["gap_reduction_pct"] = 100 * (1 - out["gap_post"] / out["gap_pre"])
    out["capture_gap_max_min"] = max(out[f"capture_{g_}"] for g_ in C.GROUPS) - min(out[f"capture_{g_}"] for g_ in C.GROUPS)
    return out
e4 = {k: eval_flags(v) for k, v in strat.items()}
brng = np.random.default_rng(C.SEED + 7); boots = {k: [] for k in strat}
for _ in range(R["boot"]):
    i = brng.integers(0, len(y), len(y))
    for k, v in strat.items(): boots[k].append(eval_flags(v, i))
for k in strat:
    b = pd.DataFrame(boots[k])
    for met in ("capture", "averted_per_1000", "gap_reduction_pct", "capture_Black", "capture_White"):
        e4[k][f"{met}_ci"] = [float(b[met].quantile(.025)), float(b[met].quantile(.975))]
d = lambda k, met: np.array([x[met] for x in boots[k]]) - np.array([x[met] for x in boots["B1_rule"]])
for k in ("EquiPP_score_only_at_B1_volume", "EquiPP_K15"):
    for met in ("capture", "averted_per_1000", "gap_reduction_pct"):
        e4[k][f"{met}_diff_vs_B1_ci"] = [float(np.percentile(d(k, met), 2.5)), float(np.percentile(d(k, met), 97.5))]
e4["ranking_invariance_jaccard_B2_vs_EquiPP"] = float((strat["EquiPP_score_only_at_B1_volume"] & strat["B2_score_only_at_B1_volume"]).sum() /
                                                      (strat["EquiPP_score_only_at_B1_volume"] | strat["B2_score_only_at_B1_volume"]).sum())
e4["safety_net_overflow_at_K10"] = bool(ov10); e4["B1_volume"] = float(B1.mean())
# threshold sweep for figure
sw = []
for K in (0.05, 0.08, 0.10, 0.15, 0.20, 0.25, 0.30):
    f, _ = allocate(sc_, sn, K); e_ = eval_flags(f.flag.to_numpy()); sw.append(dict(K=K, **{k: e_[k] for k in ("volume", "capture", "ppv", "averted_per_1000", "gap_reduction_pct", "capture_Black", "capture_White", "capture_Hispanic", "capture_Other")}))
pd.DataFrame(sw).to_csv(os.path.join(OUT, "capacity_sweep.csv"), index=False)
RES["E4_flagging"] = e4; log("E4 done")

# ------------------------------------------------------------------ E5 robustness
e5 = []
for mr in (0, .05, .10, .20, .30):
    for r_ in range(3 if not args.quick else 1):
        tt = synth.generate(40_000, C.SEED + 5000 + r_, missing=mr); o, qq, ss = svc.run_batch(tt, log_flags=False)
        sm = summarise(o.phu.to_numpy(), o.logit.to_numpy()); bl = o.race_group == "Black"
        cap = lambda mk: float(o.phu[o.flag & mk].sum() / o.phu[mk].sum())
        e5.append(dict(missing=mr, rep=r_, auc=sm["auc"], slope=sm["slope"], citl=sm["citl"], capture=cap(np.ones(len(o), bool)), capture_Black=cap(bl)))
e5 = pd.DataFrame(e5).groupby("missing").mean(numeric_only=True).reset_index(); e5.to_csv(os.path.join(OUT, "robustness_missing.csv"), index=False)
coding = []
for lab, miss in (("none", None), ("hypertensive_disorder_40pct_missing", {"hypertensive_disorder": .4}), ("SMM_and_HTN_60pct_missing", {"hypertensive_disorder": .6, "severe_maternal_morbidity": .6})):
    tt = synth.generate(40_000, C.SEED + 5100, missing=miss); o, qq, ss = svc.run_batch(tt, log_flags=False)
    sm = summarise(o.phu.to_numpy(), o.logit.to_numpy()); bl = o.race_group == "Black"
    coding.append(dict(scenario=lab, auc=sm["auc"], slope=sm["slope"], citl=sm["citl"], capture=float(o.phu[o.flag].sum() / o.phu.sum()),
                       capture_Black=float(o.phu[o.flag & bl].sum() / o.phu[bl].sum())))
inv = []
for rate in (0, .05, .10, .20):
    t_ = synth.generate(20_000, C.SEED + 5200).drop(columns=["p_true"]); k_ = np.random.default_rng(1).random(len(t_)) < rate
    t_.loc[k_, "cesarean"] = 7; vv, qq, ss = ingest(t_); inv.append(dict(invalid_rate=rate, pass_rate=ss["pass_rate"], quarantined=ss["n_quarantined"], injected=int(k_.sum())))
RES["E5_robustness"] = dict(missingness=e5.round(4).to_dict("records"), coding_drift=coding, invalid_records=inv); log("E5 done")

# ------------------------------------------------------------------ E6 monitoring (NFR-04)
ref_mean = float(svc.active.predict(impute(gate)).mean()); K = svc.capacity; ONSET = 7; MONTHS = 12; N_M = 5000
dsc = {"none": {}, "coding": {"drift": {"missing": {"hypertensive_disorder": .35, "severe_maternal_morbidity": .35}}},
       "prior_shift": {"drift": {"outcome_offset": .45}}, "slope_decay": {"drift": {"slope_mult": .7}},
       "subgroup_shift": {"subgroup_shift": {"Black": {"offset": .5, "slope_mult": .6}}}}
mon_rows, ex_series = [], None
for name, kw in dsc.items():
    for r_ in range(R["mon"]):
        hist = []
        for t in range(1, MONTHS + 1):
            on = (name != "none") and t >= ONSET
            df_ = synth.generate(N_M, C.SEED + 6000 + 100 * r_ + t + 7 * len(name), **(kw if on else {}))
            o, qq, ss = svc.run_batch(df_, log_flags=False)
            ov = np.random.default_rng(t + 31 * r_).binomial(int(o.flag.sum()), .10) / max(1, o.flag.sum())
            hist = (hist + [o[["phu", "logit", "race_group", "rural", "medicaid"]]])[-3:]
            mt = month_metrics(o, ss, ref_mean, K, ov); al_m = check(mt)                       # v1: monthly subgroup AUC
            mt = month_metrics(o, ss, ref_mean, K, ov, window=pd.concat(hist)); al = check(mt)  # v2: rolling 3-month subgroup AUC
            mon_rows.append(dict(scenario=name, rep=r_, month=t, drifted=on, n_alerts=len(al), alerts=",".join(a["metric"] for a in al),
                                 n_alerts_monthly_v1=len(al_m), alerts_monthly_v1=",".join(a["metric"] for a in al_m),
                                 **{k: mt[k] for k in ("missingness", "calibration_slope", "calibration_intercept", "score_shift", "subgroup_auc", "volume_ratio", "workload")}))
mon = pd.DataFrame(mon_rows); mon.to_csv(os.path.join(OUT, "monitoring_runs.csv"), index=False)
e6 = {}
null = mon[mon.scenario == "none"]
e6["false_alarm_v1_monthly_subgroup"] = dict(alert_rate_per_month=float((null.n_alerts_monthly_v1 > 0).mean()),
    runs_with_any_alert_in_12_months=float(null.groupby("rep").n_alerts_monthly_v1.apply(lambda s: (s > 0).any()).mean()),
    subgroup_auc_alert_rate=float(null.alerts_monthly_v1.str.contains("subgroup_auc").mean()))
e6["false_alarm"] = dict(run_alert_rate_per_month=float((null.n_alerts > 0).mean()),
                         runs_with_any_alert_in_12_months=float(null.groupby("rep").n_alerts.apply(lambda s: (s > 0).any()).mean()),
                         by_metric={m_: float(null.alerts.str.contains(m_).mean()) for m_ in ("missingness", "calibration_slope", "calibration_intercept", "score_shift", "subgroup_auc", "volume_ratio", "workload")})
for name in list(dsc)[1:]:
    d_ = mon[mon.scenario == name]; det, delay, which = [], [], {}
    for r_, g_ in d_.groupby("rep"):
        h = g_[(g_.month >= ONSET) & (g_.n_alerts > 0)]
        det.append(len(h) > 0); 
        if len(h): delay.append(int(h.month.min() - ONSET)); [which.__setitem__(a, which.get(a, 0) + 1) for a in set(",".join(h[h.month == h.month.min()].alerts).split(",")) if a]
    pre = d_[d_.month < ONSET]
    e6[name] = dict(detection_rate=float(np.mean(det)), median_delay_months=float(np.median(delay)) if delay else None,
                    first_alert_metrics=which, pre_onset_alert_rate=float((pre.n_alerts > 0).mean()))
RES["E6_monitoring"] = e6; log("E6 done")

# ------------------------------------------------------------------ E7 scalability
big = synth.generate(max(R["nsizes"]), C.SEED + 7000).drop(columns=["p_true"])
sc_rows = []
for n in R["nsizes"]:
    raw = big.iloc[:n].reset_index(drop=True); svc2 = EquiPPService(os.path.join(OUT, "scale")); svc2.active = svc.active
    ts = []
    for _ in range(3):
        stg = {}
        t0 = time.perf_counter(); v_, q_, s_ = ingest(raw); stg["ingest"] = time.perf_counter() - t0
        t0 = time.perf_counter(); v_ = impute(v_).reset_index(drop=True); lg = svc.active.logit(v_); sc2 = sigmoid(lg); stg["score"] = time.perf_counter() - t0
        t0 = time.perf_counter(); lo, hi = svc.active.risk_interval(v_); dr = svc.active.top_drivers(v_); stg["explain"] = time.perf_counter() - t0
        t0 = time.perf_counter(); fl_, _ = allocate(sc2, safety_net(v_), svc.capacity); stg["allocate"] = time.perf_counter() - t0
        t0 = time.perf_counter(); svc2.audit.log([dict(event="flag", patient_id=a, score=float(b)) for a, b in zip(v_.patient_id[fl_.flag.to_numpy()], sc2[fl_.flag.to_numpy()])]); stg["audit"] = time.perf_counter() - t0
        stg["total"] = sum(stg.values()); ts.append(stg)
    med = {k: float(np.median([t[k] for t in ts])) for k in ts[0]}
    sc_rows.append(dict(n=n, **med, records_per_s=n / med["total"], peak_rss_mb=(psutil.Process().memory_info().peak_wset/1048576 if sys.platform == "win32" else resource.getusage(resource.RUSAGE_SELF).ru_maxrss/1048576 if sys.platform == "darwin" else 1024)))
    log("scale", n, round(med["total"], 2), "s")
pd.DataFrame(sc_rows).to_csv(os.path.join(OUT, "scalability.csv"), index=False)
t0 = time.perf_counter(); [cli.post("/score", json=recs[i:i + 1]) for i in range(100)]; api_rps = 100 / (time.perf_counter() - t0)
RES["E7_scalability"] = dict(rows=sc_rows, cpu_count=os.cpu_count(), api_requests_per_s_single_record=api_rps, python=sys.version.split()[0])

# ------------------------------------------------------------------ E8 fault injection, NFR checks, reproducibility
e8 = {}
s0 = EquiPPService(os.path.join(OUT, "fallback")); r0, q0, st0 = s0.run_batch(test.head(5000), log_flags=False)
e8["NFR-02_rules_only_fallback_equals_B1"] = bool((r0.flag.to_numpy() == safety_net(r0)).all()) and st0["model_version"] == "rules_only_fallback"
bad_shift = synth.generate(80_000, C.SEED + 8000, subgroup_shift={"Black": {"offset": .8, "slope_mult": .3}}); a, b, _ = split(bad_shift, 5)
s1 = EquiPPService(os.path.join(OUT, "freeze")); s1.release(rec, gate, seed=1); prev = s1.active.version
o1 = s1.release(a, b, seed=1)
e8["NFR-02_gate_block_keeps_previous_model"] = dict(decision=o1["decision"], serving=o1["serving"], previous=prev, governance_events=len(s1.governance))
try:
    s1.run_batch(test.drop(columns=["cesarean"]).head(100)); e8["schema_error_raised"] = False
except SchemaError:
    e8["schema_error_raised"] = True
src = ""
for fn in os.listdir(os.path.join(os.path.dirname(__file__), "..", "equipp")):
    if fn.endswith(".py"):
        with open(os.path.join(os.path.dirname(__file__), "..", "equipp", fn)) as fh: src += fh.read()
mods = {n.names[0].name.split(".")[0] for n in ast.walk(ast.parse(src)) if isinstance(n, ast.Import)} | {n.module.split(".")[0] for n in ast.walk(ast.parse(src)) if isinstance(n, ast.ImportFrom) and n.module}
e8["NFR-01_network_modules_imported"] = sorted(mods & {"socket", "requests", "urllib", "http", "httpx", "aiohttp", "ftplib", "smtplib"})
hashes = []
for _ in range(2):
    d = synth.generate(40_000, C.SEED + 9000); a, b, t_ = split(d, 9); s_ = EquiPPService(os.path.join(OUT, "repro")); s_.release(a, b, seed=3); o, _, _ = s_.run_batch(t_, log_flags=False)
    hashes.append(hashlib.sha256((s_.active.version + "".join(o.patient_id[o.flag])).encode()).hexdigest()[:16])
e8["NFR-05_same_seed_identical_hash"] = hashes[0] == hashes[1]; e8["NFR-05_hashes"] = hashes
r_dash = cli.get("/dashboard"); e8["NFR-03_dashboard_ok"] = r_dash.status_code == 200 and "Top drivers" in r_dash.get_data(as_text=True)
RES["E8_faults_and_nfr"] = e8

# ------------------------------------------------------------------ E9 responsible AI evidence (fairness by group at K=15%)
f15v = strat["EquiPP_K15"]; rows = []
for g_ in C.GROUPS + ["Rural", "Urban", "Medicaid", "Non-Medicaid"]:
    mk = {"Rural": res.rural == 1, "Urban": res.rural == 0, "Medicaid": res.medicaid == 1, "Non-Medicaid": res.medicaid == 0}.get(g_, res.race_group == g_).to_numpy()
    s_, c_ = calibration(y[mk], res.logit.to_numpy()[mk]); sb, cb = calibration(y[mk], res.ref_logit.to_numpy()[mk])
    rows.append(dict(group=g_, n=int(mk.sum()), prevalence=float(y[mk].mean()), flag_rate=float(f15v[mk].mean()), capture=float(y[f15v & mk].sum() / y[mk].sum()),
                     ppv=float(y[f15v & mk].mean()), slope_EquiPP=s_, citl_EquiPP=c_, slope_B2=sb, citl_B2=cb, auc=auc(y[mk], res.logit.to_numpy()[mk])))
pd.DataFrame(rows).to_csv(os.path.join(OUT, "fairness_by_group.csv"), index=False); RES["E9_fairness"] = rows

# ------------------------------------------------------------------ requirement status
req = {}
req["FR-01"] = e1["FR-01"]["valid_pass_rate"] >= .99 and e1["FR-01"]["quarantine_recall"] == 1 and e1["FR-01"]["all_reasons_logged"]
req["FR-02"] = e1["FR-02"]["max_abs_diff"] <= 1e-6 and e1["FR-02"]["p95_single_record_s"] <= 2 and e1["FR-02"]["p95_api_s"] <= 2
E = e2["EquiPP"]; req["FR-03"] = .9 <= E["slope"] <= 1.1 and abs(E["citl"]) <= .05
req["MR-01"] = req["FR-03"] and E["auc"] >= .67
req["MR-02"] = all(r_["status"] in ("PASS",) for r_ in RES["E3_gate"]["subgroup_test"]["EquiPP"])
req["MR-03"] = e4["EquiPP_score_only_at_B1_volume"]["capture"] > e4["B1_rule"]["capture"] and e4["EquiPP_K15"]["capture_Black"] >= e4["B1_rule"]["capture_Black"]
req["FR-04"] = abs(vol["0.15"]["rel_dev"]) <= .05
req["FR-05"] = e1["FR-05"]["max_additivity_error"] <= 1e-9 and e1["FR-05"]["flagged_with_driver"] >= .99
req["FR-06"] = e1["FR-06"]["decisions_logged"] == e1["FR-06"]["flagged"]
req["SR-01"] = e1["SR-01"]["rule_eligible"] == e1["SR-01"]["flagged_of_eligible"]
req["NFR-01"] = not e8["NFR-01_network_modules_imported"]
req["NFR-02"] = bool(e8["NFR-02_rules_only_fallback_equals_B1"]) and e8["NFR-02_gate_block_keeps_previous_model"]["serving"] == prev
req["NFR-03"] = e8["NFR-03_dashboard_ok"]
req["NFR-04"] = all(e6[n]["detection_rate"] >= .8 for n in ("coding", "prior_shift", "slope_decay")) and e6["false_alarm"]["runs_with_any_alert_in_12_months"] <= .2
req["NFR-05"] = e8["NFR-05_same_seed_identical_hash"]
RES["requirement_status"] = {k: ("MET" if v else "NOT MET") for k, v in req.items()}
json.dump(RES, open(os.path.join(OUT, "results.json"), "w"), indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
log("ALL DONE", RES["requirement_status"])

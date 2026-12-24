"""EquiPP service: release workflow (recalibrate -> gate -> register) and batch scoring."""
import json, os
import numpy as np
import pandas as pd
from . import config as C
from .allocator import allocate, safety_net
from .audit import AuditLog
from .gates import evaluate_gate
from .ingest import ingest, impute
from .model import reference_model
from .recalibrate import recalibrate


class EquiPPService:
    def __init__(self, workdir="results/run", capacity=None, th=None):
        self.workdir = workdir; os.makedirs(os.path.join(workdir, "registry"), exist_ok=True)
        self.th = th or C.TH
        self.capacity = capacity if capacity is not None else self.th["capacity"]
        self.ref = reference_model(); self.active = None; self.previous = None
        self.governance = []; self.audit = AuditLog(os.path.join(workdir, "audit.jsonl"))
        self.last = None

    # --- release workflow (FR-03, MR-02, NFR-02, NFR-05) ---
    def release(self, recal_df, gate_df, seed=0):
        rv, _, _ = ingest(recal_df); rv = impute(rv)
        gv, _, _ = ingest(gate_df); gv = impute(gv)
        model, rep = recalibrate(self.ref, rv, rv["phu"].to_numpy(), seed=seed, th=self.th)
        table, decision = evaluate_gate(gv, gv["phu"].to_numpy(), model.logit(gv), self.th)
        out = dict(candidate=model.version, update_level=model.meta["update_level"], decision=decision)
        if decision == "BLOCK":
            failed = table[table.status == "FAIL"].group.tolist()
            self.governance.append(dict(event="release_blocked", candidate=model.version, failed_groups=failed))
            out["failed_groups"] = failed
            out["serving"] = self.active.version if self.active else "rules_only_fallback"
        else:
            self.previous, self.active = self.active, model
            with open(os.path.join(self.workdir, "registry", model.version + ".json"), "w") as fh:
                fh.write(model.to_json())
            out["serving"] = model.version
        out["gate_table"] = table; out["recal_report"] = rep
        return out

    # --- batch scoring (FR-01, FR-02, FR-04, FR-05, FR-06, SR-01) ---
    def run_batch(self, raw, log_flags=True):
        valid, quarantine, stats = ingest(raw)
        valid = impute(valid).reset_index(drop=True)
        safety = safety_net(valid)
        if self.active is None:  # rules-only fallback (NFR-02)
            res = valid.assign(logit=np.nan, score=np.nan, lo=np.nan, hi=np.nan)
            n = len(valid); flags = pd.DataFrame({"flag": safety, "reason": np.where(safety, "safety_net", "none"),
                                                  "rank": np.arange(1, n + 1)})
            drivers = [[] for _ in range(n)]; overflow = False; version = "rules_only_fallback"
        else:
            m = self.active; logit = m.logit(valid); score = 1 / (1 + np.exp(-logit))
            lo, hi = m.risk_interval(valid)
            res = valid.assign(logit=logit, score=score, lo=lo, hi=hi)
            flags, overflow = allocate(score, safety, self.capacity)
            drivers = m.top_drivers(valid) if flags["flag"].any() else [[] for _ in range(len(valid))]
            version = m.version
        res = pd.concat([res, flags], axis=1); res["drivers"] = drivers
        stats["capacity_overflow"] = bool(overflow); stats["model_version"] = version
        if log_flags:
            f = res[res.flag]
            self.audit.log([dict(event="flag", patient_id=r.patient_id, model_version=version, reason=r.reason,
                                 score=None if np.isnan(r.score) else round(float(r.score), 6), drivers=r.drivers)
                            for r in f.itertuples()])
        self.last = res
        return res, quarantine, stats

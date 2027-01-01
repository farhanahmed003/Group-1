"""Append-only audit log of navigator decisions and overrides (FR-06)."""
import json, os
import numpy as np


class AuditLog:
    def __init__(self, path):
        self.path = path
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        open(path, "a").close()
        self.n_logged = 0

    def log(self, records):
        with open(self.path, "a") as fh:
            for r in records:
                fh.write(json.dumps(r, default=str) + "\n"); self.n_logged += 1

    def read(self):
        with open(self.path) as fh:
            return [json.loads(line) for line in fh if line.strip()]


def simulate_decisions(patient_ids, model_version, rng, override_rate=0.10, n_navigators=10):
    """Simulated navigator workflow: accept / override(with reason) for each flagged patient."""
    over = rng.random(len(patient_ids)) < override_rate
    nav = rng.integers(1, n_navigators + 1, len(patient_ids))
    return [dict(patient_id=p, model_version=model_version, navigator=f"N{n:02d}",
                 decision="override" if o else "accept", reason="clinical_judgement" if o else "")
            for p, o, n in zip(patient_ids, over, nav)]

"""Integration and system tests: release workflow, fallback, API, audit, monitoring, reproducibility."""
import hashlib, os, shutil, tempfile, unittest
from tests.common import *
from equipp import config as C
from equipp.api import create_app
from equipp.ingest import SchemaError
from equipp.monitor import check, month_metrics
from equipp.pipeline import EquiPPService


class TestSystem(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp(); cls.a, cls.b, cls.t = parts(cohort(40000))
        cls.svc = EquiPPService(os.path.join(cls.tmp, "run")); cls.rel = cls.svc.release(cls.a, cls.b, seed=1)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def test_release_registers_versioned_model(self):
        self.assertIn(self.rel["decision"], ("RELEASE", "RELEASE_WITH_REVIEW"))
        self.assertTrue(os.path.exists(os.path.join(self.tmp, "run", "registry", self.svc.active.version + ".json")))   # NFR-05

    def test_batch_flags_audit_and_explanations(self):
        res, q, st = self.svc.run_batch(self.t.head(3000)); fl = res[res.flag]
        self.assertAlmostEqual(res.flag.mean(), C.TH["capacity"], delta=0.01)
        self.assertEqual(len([r for r in self.svc.audit.read() if r["event"] == "flag"]) >= len(fl), True)   # FR-06
        self.assertTrue(all(len(d) > 0 for d in fl.drivers))                                                     # FR-05

    def test_rules_only_fallback_when_no_model(self):
        s = EquiPPService(os.path.join(self.tmp, "fb")); res, _, st = s.run_batch(self.t.head(2000))
        self.assertEqual(st["model_version"], "rules_only_fallback")
        from equipp.allocator import safety_net
        self.assertTrue((res.flag.to_numpy() == safety_net(res)).all())                                          # NFR-02

    def test_blocked_release_keeps_previous_model(self):
        sh = cohort(40000, seed=88, subgroup_shift={"Black": {"offset": 0.8, "slope_mult": 0.3}}); a, b, _ = parts(sh, 3)
        prev = self.svc.active.version; o = self.svc.release(a, b, seed=1)
        self.assertEqual(o["decision"], "BLOCK"); self.assertEqual(self.svc.active.version, prev); self.assertTrue(self.svc.governance)

    def test_schema_failure_rejects_batch(self):
        with self.assertRaises(SchemaError):
            self.svc.run_batch(self.t.drop(columns=["medicaid"]).head(10))

    def test_api_score_health_dashboard(self):
        cli = create_app(self.svc).test_client(); self.assertEqual(cli.get("/health").status_code, 200)
        recs = self.t.head(5)[["patient_id", *C.FEATURES]].to_dict("records"); r = cli.post("/score", json=recs).get_json()
        self.assertEqual(len(r["results"]), 5); self.svc.run_batch(self.t.head(500))
        self.assertIn("Top drivers", cli.get("/dashboard").get_data(as_text=True))

    def test_no_network_imports(self):                                                                            # NFR-01
        import ast, glob
        mods = set()
        for f in glob.glob(os.path.join(os.path.dirname(__file__), "..", "equipp", "*.py")):
            with open(f) as fh:
                tree = ast.parse(fh.read())
            for n in ast.walk(tree):
                if isinstance(n, ast.Import): mods |= {x.name.split(".")[0] for x in n.names}
                if isinstance(n, ast.ImportFrom) and n.module: mods.add(n.module.split(".")[0])
        self.assertFalse(mods & {"socket", "requests", "urllib", "http", "httpx"})

    def test_monitor_flags_drift_but_not_baseline(self):                                                          # NFR-04
        ref_mean = float(self.svc.active.predict(self.b.fillna(0)).mean())
        def run(**kw):
            r, _, s = self.svc.run_batch(cohort(5000, 901, **kw), log_flags=False); return check(month_metrics(r, s, ref_mean, self.svc.capacity, 0.1))
        self.assertLessEqual(len(run()), 1)
        self.assertTrue(any(a["metric"] == "calibration_intercept" for a in run(drift={"outcome_offset": 0.6})))
        self.assertTrue(any(a["metric"] == "missingness" for a in run(drift={"missing": {"hypertensive_disorder": 0.4}})))

    def test_reproducibility_same_seed_same_output(self):                                                         # NFR-05
        def go():
            s = EquiPPService(os.path.join(self.tmp, "rp")); s.release(self.a, self.b, seed=5); r, _, _ = s.run_batch(self.t.head(4000), log_flags=False)
            return hashlib.sha256((s.active.version + "".join(r.patient_id[r.flag])).encode()).hexdigest()
        self.assertEqual(go(), go())

    def test_partitions_are_disjoint(self):                                                                       # leakage control
        ids = [set(p.patient_id) for p in (self.a, self.b, self.t)]
        self.assertFalse(ids[0] & ids[1] or ids[0] & ids[2] or ids[1] & ids[2])


if __name__ == "__main__":
    unittest.main()

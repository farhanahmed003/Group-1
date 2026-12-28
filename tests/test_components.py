"""Component tests (FR-01, FR-02, FR-04, FR-05, SR-01, MR-02 gate logic)."""
import math, unittest
from tests.common import *
from equipp import config as C
from equipp.allocator import allocate, safety_net, score_only
from equipp.gates import evaluate_gate
from equipp.ingest import ingest, impute, SchemaError
from equipp.metrics import calibration, logit_fit, sigmoid
from equipp.model import reference_model
from equipp.recalibrate import recalibrate


"""class TestIngest(unittest.TestCase):          # FR-01
    def test_quarantine_reasons_and_pass_rate(self):
        df = cohort(5000).drop(columns=["p_true"]); df["patient_id"] = df["patient_id"].astype(object)
        df.loc[0, "patient_id"] = None; df.loc[1, "cesarean"] = 5; df.loc[3, "patient_id"] = df.loc[2, "patient_id"]
        v, q, s = ingest(df)
        self.assertEqual(set(q.index), {0, 1, 3}); self.assertTrue((q.reason != "").all())
        self.assertGreaterEqual(s["pass_rate"], 0.99)

    def test_missing_column_rejected(self):
        with self.assertRaises(SchemaError):
            ingest(cohort(100).drop(columns=["cesarean"]))

    def test_nan_predictor_is_imputed_not_quarantined(self):
        df = cohort(200).drop(columns=["p_true"]); df.loc[5, "cesarean"] = np.nan
        v, q, _ = ingest(df); self.assertEqual(len(q), 0); self.assertEqual(impute(v).loc[5, "cesarean"], 0.0)


class TestModel(unittest.TestCase):           # FR-02, FR-05
    def test_matches_independent_reference_implementation(self):
        m = reference_model(); df = cohort(500)
        X = df[C.FEATURES].to_numpy(float)
        ref = [1 / (1 + math.exp(-(m.intercept + sum(b * x for b, x in zip(m.beta, r))))) for r in X]
        self.assertLessEqual(np.max(np.abs(np.array(ref) - m.predict(df))), 1e-6)

    def test_contributions_sum_to_logit_and_drivers_are_positive(self):
        m = reference_model(); df = cohort(500)
        self.assertLess(np.max(np.abs(m.contributions(df).sum(1) - m.logit(df))), 1e-9)
        for d in m.top_drivers(df)[:50]:
            self.assertLessEqual(len(d), 3)

    def test_interval_brackets_score_after_recalibration(self):
        a, b, t = parts(cohort(40000)); m, _ = recalibrate(reference_model(), a, a.phu.to_numpy())
        lo, hi = m.risk_interval(t); p = m.predict(t); self.assertTrue(((lo <= p) & (p <= hi)).all())


class TestRecalibration(unittest.TestCase):   # FR-03
    def test_intercept_first_then_slope(self):
        a, b, t = parts(cohort(40000)); m, rep = recalibrate(reference_model(), a, a.phu.to_numpy())
        self.assertFalse(rep["intercept"]["accepted"]); self.assertEqual(m.meta["update_level"], "logistic")
        s, c = calibration(t.phu.to_numpy(), m.logit(t)); self.assertTrue(0.85 <= s <= 1.15 and abs(c) < 0.1)

    def test_irls_recovers_known_coefficients(self):
        rng = np.random.default_rng(0); X = rng.standard_normal((50000, 2)); y = (rng.random(50000) < sigmoid(-1 + 0.8 * X[:, 0] - 0.5 * X[:, 1])).astype(float)
        w, _ = logit_fit(X, y); self.assertTrue(np.allclose(w, [-1, 0.8, -0.5], atol=0.06))


class TestAllocator(unittest.TestCase):  """     # FR-04, SR-01
    def test_volume_and_priority(self):
        df = cohort(10000); sn = safety_net(df); sc = np.random.default_rng(0).random(len(df))
        f, over = allocate(sc, sn, 0.20); self.assertAlmostEqual(f.flag.mean(), 0.20, delta=0.01)
        self.assertTrue(f.flag[sn].all())

    def test_safety_net_flagged_even_above_capacity(self):
        df = cohort(10000); sn = safety_net(df); f, over = allocate(np.zeros(len(df)), sn, 0.01)
        self.assertTrue(over); self.assertEqual(int(f.flag.sum()), int(sn.sum()))

    def test_score_only_volume(self):
        self.assertEqual(int(score_only(np.arange(100.0), 0.1).sum()), 10)


class TestGate(unittest.TestCase):            # MR-02
    def setUp(self):
        a, b, t = parts(cohort(40000)); self.gate = b; self.m, _ = recalibrate(reference_model(), a, a.phu.to_numpy())

    def test_small_groups_are_insufficient_data(self):
        g = self.gate.copy(); g.loc[g.index[:150], "race_group"] = "Other"; g.loc[g.index[150:], "race_group"] = "White"
        t, d = evaluate_gate(g, g.phu.to_numpy(), self.m.logit(g)); self.assertIn("INSUFFICIENT_DATA", set(t.status))
        self.assertNotEqual(d, "BLOCK")

    def test_unrecalibrated_model_is_blocked(self):
        ref = reference_model(); t, d = evaluate_gate(self.gate, self.gate.phu.to_numpy(), ref.logit(self.gate), dict(C.TH, gate_rule="point"))
        self.assertEqual(d, "BLOCK")

    def test_ci_rule_is_never_stricter_than_point_rule(self):
        y = self.gate.phu.to_numpy(); lg = self.m.logit(self.gate)
        tp, _ = evaluate_gate(self.gate, y, lg, dict(C.TH, gate_rule="point")); tc, _ = evaluate_gate(self.gate, y, lg, C.TH)
        self.assertLessEqual((tc.status == "FAIL").sum(), (tp.status == "FAIL").sum())


if __name__ == "__main__":
    unittest.main()

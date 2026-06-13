import unittest

from retrainradar.cost.model import CostInputs, evaluate
from retrainradar.decision.engine import Action, Policy, decide
from retrainradar.drift.detectors import DriftMethod, DriftReport, FeatureDrift


def _report(severity: float) -> DriftReport:
    return DriftReport((FeatureDrift("f", DriftMethod.PSI, severity, severity),))


CHEAP_RETRAIN = CostInputs(
    retrain_cost=1_000,
    requests_per_cycle=100_000,
    value_per_correct=1.0,
    baseline_error_rate=0.1,
)
EXPENSIVE_RETRAIN = CostInputs(
    retrain_cost=1_000_000,
    requests_per_cycle=10_000,
    value_per_correct=1.0,
    baseline_error_rate=0.1,
)


class CostModelTests(unittest.TestCase):
    def test_no_drift_means_no_degradation(self):
        d = evaluate(0.0, CHEAP_RETRAIN)
        self.assertEqual(d.degradation_cost, 0.0)
        self.assertEqual(d.net_benefit, -CHEAP_RETRAIN.retrain_cost)

    def test_degradation_scales_with_severity(self):
        low = evaluate(0.2, CHEAP_RETRAIN).degradation_cost
        high = evaluate(0.8, CHEAP_RETRAIN).degradation_cost
        self.assertGreater(high, low)

    def test_breakeven_is_consistent_with_net_benefit(self):
        d = evaluate(0.5, CHEAP_RETRAIN)
        # at exactly breakeven severity, net benefit should be ~0
        at_breakeven = evaluate(d.breakeven_severity, CHEAP_RETRAIN)
        self.assertAlmostEqual(at_breakeven.net_benefit, 0.0, places=4)

    def test_invalid_severity_raises(self):
        with self.assertRaises(ValueError):
            evaluate(1.5, CHEAP_RETRAIN)

    def test_invalid_error_rate_raises(self):
        with self.assertRaises(ValueError):
            CostInputs(100, 100, 1.0, baseline_error_rate=2.0)


class DecisionEngineTests(unittest.TestCase):
    def test_low_drift_waits(self):
        rec = decide(_report(0.1), CHEAP_RETRAIN)
        self.assertEqual(rec.action, Action.WAIT)

    def test_material_drift_with_cheap_retrain_retrains(self):
        rec = decide(_report(0.5), CHEAP_RETRAIN)
        self.assertEqual(rec.action, Action.RETRAIN)
        self.assertGreater(rec.cost.net_benefit, 0)

    def test_critical_drift_with_expensive_retrain_alerts(self):
        rec = decide(_report(0.7), EXPENSIVE_RETRAIN)
        self.assertEqual(rec.action, Action.ALERT)

    def test_material_but_subcritical_uneconomical_drift_waits(self):
        # severity between min and critical, retrain not worth it -> wait
        rec = decide(_report(0.3), EXPENSIVE_RETRAIN)
        self.assertEqual(rec.action, Action.WAIT)
        self.assertIn("breakeven", rec.reason)

    def test_reason_is_populated_for_every_action(self):
        for sev, costs in [(0.1, CHEAP_RETRAIN), (0.5, CHEAP_RETRAIN),
                            (0.7, EXPENSIVE_RETRAIN), (0.3, EXPENSIVE_RETRAIN)]:
            rec = decide(_report(sev), costs)
            self.assertTrue(rec.reason)

    def test_invalid_policy_raises(self):
        with self.assertRaises(ValueError):
            Policy(min_severity=0.8, critical_severity=0.5)


if __name__ == "__main__":
    unittest.main()

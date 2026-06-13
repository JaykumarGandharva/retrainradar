import unittest

from retrainradar.agent.graph import AgentContext, run
from retrainradar.cost.model import CostInputs
from retrainradar.decision.engine import Action
from retrainradar.drift.detectors import DriftMethod, DriftReport, FeatureDrift

CHEAP = CostInputs(1_000, 100_000, 1.0, 0.1)
EXPENSIVE = CostInputs(1_000_000, 10_000, 1.0, 0.1)


def report(sev: float) -> DriftReport:
    return DriftReport((FeatureDrift("f", DriftMethod.PSI, sev, sev),))


class AgentBehaviourTests(unittest.TestCase):
    def test_baseline_matches_policy_without_context(self):
        out = run(report(0.5), CHEAP)
        self.assertEqual(out.final_action, Action.RETRAIN)
        self.assertEqual(out.final_action, out.recommendation.action)

    def test_freeze_window_suppresses_retrain_to_alert(self):
        out = run(report(0.5), CHEAP, context=AgentContext(freeze_active=True))
        self.assertEqual(out.recommendation.action, Action.RETRAIN)  # policy still says retrain
        self.assertEqual(out.final_action, Action.ALERT)             # agent suppressed it
        self.assertTrue(any("freeze" in o for o in out.overrides))

    def test_repeated_alerts_escalate(self):
        out = run(report(0.7), EXPENSIVE, context=AgentContext(consecutive_alerts=2))
        self.assertEqual(out.final_action, Action.ALERT)
        self.assertTrue(out.escalated)

    def test_single_alert_does_not_escalate(self):
        out = run(report(0.7), EXPENSIVE, context=AgentContext(consecutive_alerts=0))
        self.assertFalse(out.escalated)

    def test_rationale_always_present(self):
        for sev, costs in [(0.1, CHEAP), (0.5, CHEAP), (0.7, EXPENSIVE)]:
            out = run(report(sev), costs)
            self.assertTrue(out.rationale)

    def test_custom_narrator_is_used(self):
        out = run(report(0.5), CHEAP, narrator=lambda s: "CUSTOM RATIONALE")
        self.assertEqual(out.rationale, "CUSTOM RATIONALE")

    def test_narrator_failure_falls_back_cleanly(self):
        def broken(_state):
            raise RuntimeError("LLM down")

        out = run(report(0.5), CHEAP, narrator=broken)
        # decision must survive an LLM outage
        self.assertEqual(out.final_action, Action.RETRAIN)
        self.assertIn("RETRAIN", out.rationale)


if __name__ == "__main__":
    unittest.main()

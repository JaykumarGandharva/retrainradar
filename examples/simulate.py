"""End-to-end demo — no web server, no LLM, no third-party deps.

Simulates a model whose input distribution drifts over three monitoring cycles
and shows RetrainRadar's recommendation change from WAIT to RETRAIN as the
economics cross breakeven.

    python examples/simulate.py
"""

from __future__ import annotations

import random

from retrainradar.agent.graph import AgentContext, run
from retrainradar.cost.model import CostInputs
from retrainradar.decision.engine import Action
from retrainradar.drift.detectors import detect

rng = random.Random(42)


def sample(mean: float, n: int = 1500) -> list[float]:
    return [rng.gauss(mean, 1.0) for _ in range(n)]


def main() -> None:
    reference = {"latency_ms": sample(0.0), "request_size": sample(0.0)}
    costs = CostInputs(
        retrain_cost=5_000,
        requests_per_cycle=200_000,
        value_per_correct=0.5,
        baseline_error_rate=0.08,
    )

    # progressively larger drift on one feature across cycles
    shifts = [0.1, 0.45, 1.2]
    alerts = 0

    print(f"{'cycle':<6}{'severity':<10}{'action':<10}{'net ₹':<14}rationale")
    print("-" * 92)
    for cycle, shift in enumerate(shifts, start=1):
        current = {"latency_ms": sample(shift), "request_size": sample(0.0)}
        report = detect(reference, current)
        outcome = run(
            report, costs, context=AgentContext(consecutive_alerts=alerts)
        )
        if outcome.final_action is Action.ALERT:
            alerts += 1
        rec = outcome.recommendation
        print(
            f"{cycle:<6}{rec.severity:<10.3f}{outcome.final_action.value:<10}"
            f"{rec.cost.net_benefit:<14,.0f}{rec.reason}"
        )

    print("\nFull rationale for the final cycle:")
    print(" ", outcome.rationale)


if __name__ == "__main__":
    main()

"""Retrain-vs-wait economics.

Drift severity tells you the model is *changing*; it does not tell you whether
acting is *worth it*. This module turns severity into money so the two can be
compared on one axis.

The model is intentionally simple and explicit — every term is a number an ops
team can actually estimate, and the assumptions are stated rather than hidden in
a fitted black box. The headline output is `net_benefit`: expected rupees saved
by retraining now instead of waiting one more cycle.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class CostInputs:
    retrain_cost: float          # compute + engineer time for one retrain
    requests_per_cycle: float    # prediction volume over the decision horizon
    value_per_correct: float     # business value of one correct prediction
    baseline_error_rate: float   # error rate of a freshly trained model

    def __post_init__(self) -> None:
        if self.retrain_cost < 0 or self.requests_per_cycle < 0:
            raise ValueError("costs and volumes must be non-negative")
        if not 0.0 <= self.baseline_error_rate <= 1.0:
            raise ValueError("baseline_error_rate must be a probability")


@dataclass(frozen=True, slots=True)
class CostDecision:
    degradation_cost: float   # expected loss from running the stale model a cycle
    retrain_cost: float
    net_benefit: float        # degradation avoided minus retrain spend
    breakeven_severity: float # severity at which retraining just pays for itself


def _excess_error_rate(severity: float, baseline_error_rate: float) -> float:
    # Map drift severity to *additional* error on top of baseline. A linear link
    # capped so total error stays a probability: at full drift the model is no
    # better than baseline-plus-headroom, never worse than always-wrong.
    headroom = 1.0 - baseline_error_rate
    return severity * headroom


def evaluate(severity: float, costs: CostInputs) -> CostDecision:
    if not 0.0 <= severity <= 1.0:
        raise ValueError("severity must be in [0, 1]")

    excess_error = _excess_error_rate(severity, costs.baseline_error_rate)
    degradation_cost = (
        excess_error * costs.requests_per_cycle * costs.value_per_correct
    )
    net_benefit = degradation_cost - costs.retrain_cost

    # Severity at which degradation_cost == retrain_cost. Useful on its own:
    # it tells operators how much more drift they can tolerate before acting.
    denom = (
        costs.requests_per_cycle
        * costs.value_per_correct
        * (1.0 - costs.baseline_error_rate)
    )
    breakeven = costs.retrain_cost / denom if denom > 0 else float("inf")

    return CostDecision(
        degradation_cost=degradation_cost,
        retrain_cost=costs.retrain_cost,
        net_benefit=net_benefit,
        breakeven_severity=min(breakeven, float("inf")),
    )

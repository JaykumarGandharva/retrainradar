"""Deterministic retrain policy.

This is the part that must be predictable and auditable: given a drift report
and the cost economics, it returns one of three actions with a reason. The agent
layer sits *above* this and may override or escalate, but the policy itself has
no LLM in the loop — so its behaviour is fully testable and reproducible.

Actions:
  WAIT     — drift is immaterial or retraining doesn't pay for itself yet.
  RETRAIN  — drift is material and the economics favour acting now.
  ALERT    — drift is severe but retraining is *not* economical, which usually
             means the cost inputs or the problem itself need a human's eyes.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from ..cost.model import CostDecision, CostInputs, evaluate
from ..drift.detectors import DriftReport


class Action(str, Enum):
    WAIT = "wait"
    RETRAIN = "retrain"
    ALERT = "alert"


@dataclass(frozen=True, slots=True)
class Policy:
    # Below this, drift is treated as noise regardless of economics.
    min_severity: float = 0.2
    # Severity above which we refuse to silently wait even if net_benefit < 0.
    critical_severity: float = 0.6

    def __post_init__(self) -> None:
        if not 0.0 <= self.min_severity <= self.critical_severity <= 1.0:
            raise ValueError("require 0 <= min_severity <= critical_severity <= 1")


@dataclass(frozen=True, slots=True)
class Recommendation:
    action: Action
    severity: float
    cost: CostDecision
    reason: str
    drifted_features: tuple[str, ...]


def decide(
    drift: DriftReport,
    costs: CostInputs,
    policy: Policy = Policy(),
) -> Recommendation:
    severity = drift.max_severity
    cost = evaluate(severity, costs)
    drifted = tuple(f.feature for f in drift.drifted)

    if severity < policy.min_severity:
        action = Action.WAIT
        reason = (
            f"max drift {severity:.2f} below action threshold "
            f"{policy.min_severity:.2f}; model considered stable"
        )
    elif cost.net_benefit > 0:
        action = Action.RETRAIN
        reason = (
            f"drift {severity:.2f} projects ₹{cost.degradation_cost:,.0f} "
            f"degradation vs ₹{cost.retrain_cost:,.0f} retrain — "
            f"net ₹{cost.net_benefit:,.0f} in favour of retraining"
        )
    elif severity >= policy.critical_severity:
        action = Action.ALERT
        reason = (
            f"drift {severity:.2f} is critical but retraining is not yet "
            f"economical (net ₹{cost.net_benefit:,.0f}); needs human review of "
            f"cost assumptions or data quality"
        )
    else:
        action = Action.WAIT
        reason = (
            f"drift {severity:.2f} is material but below breakeven "
            f"({cost.breakeven_severity:.2f}); cheaper to wait one cycle"
        )

    return Recommendation(action, severity, cost, reason, drifted)

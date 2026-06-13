"""HTTP surface for RetrainRadar.

One endpoint does the real work: POST /evaluate takes reference and current
feature windows plus cost inputs, runs the agent, and returns the action with a
rationale. Validation lives in the Pydantic models so malformed payloads are
rejected at the boundary with a clear 422 rather than blowing up downstream.

FastAPI and Pydantic are optional extras — `pip install retrainradar[api]`. The
core decision library has no web dependency.
"""

from __future__ import annotations

from typing import Optional

from fastapi import FastAPI
from pydantic import BaseModel, Field, field_validator

from ..agent.graph import AgentContext, run
from ..cost.model import CostInputs
from ..decision.engine import Policy
from ..drift.detectors import DriftMethod, detect


class EvaluateRequest(BaseModel):
    reference: dict[str, list[float]] = Field(
        ..., description="feature -> training-window values"
    )
    current: dict[str, list[float]] = Field(
        ..., description="feature -> recent production values"
    )
    method: DriftMethod = DriftMethod.PSI

    retrain_cost: float = Field(..., ge=0)
    requests_per_cycle: float = Field(..., ge=0)
    value_per_correct: float = Field(..., gt=0)
    baseline_error_rate: float = Field(..., ge=0, le=1)

    min_severity: float = Field(0.2, ge=0, le=1)
    critical_severity: float = Field(0.6, ge=0, le=1)

    consecutive_alerts: int = Field(0, ge=0)
    freeze_active: bool = False

    @field_validator("reference", "current")
    @classmethod
    def _non_empty(cls, v: dict[str, list[float]]) -> dict[str, list[float]]:
        if not v:
            raise ValueError("feature map must not be empty")
        if any(len(vals) == 0 for vals in v.values()):
            raise ValueError("every feature must have at least one value")
        return v


class FeatureDriftOut(BaseModel):
    feature: str
    statistic: float
    severity: float


class EvaluateResponse(BaseModel):
    action: str
    severity: float
    rationale: str
    escalated: bool
    net_benefit: float
    breakeven_severity: float
    drifted_features: list[str]
    overrides: list[str]
    per_feature: list[FeatureDriftOut]


def create_app(narrator: Optional[object] = None) -> FastAPI:
    app = FastAPI(title="RetrainRadar", version="0.1.0")

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/evaluate", response_model=EvaluateResponse)
    def evaluate(req: EvaluateRequest) -> EvaluateResponse:
        report = detect(req.reference, req.current, method=req.method)
        costs = CostInputs(
            retrain_cost=req.retrain_cost,
            requests_per_cycle=req.requests_per_cycle,
            value_per_correct=req.value_per_correct,
            baseline_error_rate=req.baseline_error_rate,
        )
        policy = Policy(
            min_severity=req.min_severity,
            critical_severity=req.critical_severity,
        )
        context = AgentContext(
            consecutive_alerts=req.consecutive_alerts,
            freeze_active=req.freeze_active,
        )
        outcome = run(report, costs, policy, context, narrator=narrator)  # type: ignore[arg-type]

        return EvaluateResponse(
            action=outcome.final_action.value,
            severity=outcome.recommendation.severity,
            rationale=outcome.rationale,
            escalated=outcome.escalated,
            net_benefit=outcome.recommendation.cost.net_benefit,
            breakeven_severity=outcome.recommendation.cost.breakeven_severity,
            drifted_features=list(outcome.recommendation.drifted_features),
            overrides=outcome.overrides,
            per_feature=[
                FeatureDriftOut(
                    feature=f.feature, statistic=f.statistic, severity=f.severity
                )
                for f in report.features
            ],
        )

    return app


app = create_app()

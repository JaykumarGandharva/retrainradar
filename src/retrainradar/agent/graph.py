"""Agentic decision layer built on LangGraph.

The deterministic policy in `decision.engine` answers "what should happen?".
This layer answers "what should happen, accounting for context the policy can't
see?" — flapping between cycles, repeated alerts, an operator freeze window — and
produces a narrated justification.

Design choices that matter:

  - The policy stays the single source of truth for the *baseline* action. The
    agent may escalate or suppress, never silently invent a RETRAIN the
    economics don't support. This keeps the LLM from being a safety hole.
  - The graph runs with or without an LLM. With one, the `narrate` node writes a
    natural-language rationale; without (no API key, or in CI), it falls back to
    the policy's own reason string. The control flow is identical either way, so
    tests exercise the real graph.
  - LangGraph is imported lazily so the core package installs without it.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Optional, TypedDict

from ..cost.model import CostInputs
from ..decision.engine import Action, Policy, Recommendation, decide
from ..drift.detectors import DriftReport


@dataclass(frozen=True, slots=True)
class AgentContext:
    """Signals the stateless policy cannot know on its own."""
    consecutive_alerts: int = 0      # how many cycles we've alerted in a row
    last_action: Optional[Action] = None
    freeze_active: bool = False      # operator has paused automated retraining


@dataclass(slots=True)
class AgentOutcome:
    recommendation: Recommendation
    final_action: Action
    rationale: str
    escalated: bool = False
    overrides: list[str] = field(default_factory=list)


class _GraphState(TypedDict):
    drift: DriftReport
    costs: CostInputs
    policy: Policy
    context: AgentContext
    recommendation: Optional[Recommendation]
    final_action: Optional[Action]
    overrides: list[str]
    rationale: Optional[str]


Narrator = Callable[[_GraphState], str]


def _assess(state: _GraphState) -> _GraphState:
    state["recommendation"] = decide(state["drift"], state["costs"], state["policy"])
    return state


def _apply_context(state: _GraphState) -> _GraphState:
    rec = state["recommendation"]
    assert rec is not None
    ctx = state["context"]
    action = rec.action
    overrides: list[str] = []

    # A freeze window means no automated retraining; downgrade to an alert so a
    # human still sees the signal instead of losing it.
    if action is Action.RETRAIN and ctx.freeze_active:
        action = Action.ALERT
        overrides.append("retrain suppressed: operator freeze active")

    # Repeated alerts that never get actioned are themselves a signal — escalate
    # the language so it stops blending into the noise.
    if action is Action.ALERT and ctx.consecutive_alerts >= 2:
        overrides.append(
            f"escalated: {ctx.consecutive_alerts + 1} consecutive alerts "
            f"without resolution"
        )

    state["final_action"] = action
    state["overrides"] = overrides
    return state


def _fallback_narrative(state: _GraphState) -> str:
    rec = state["recommendation"]
    assert rec is not None
    lines = [f"Action: {state['final_action'].value.upper()}", rec.reason]
    if rec.drifted_features:
        lines.append(f"Drifted features: {', '.join(rec.drifted_features)}.")
    lines.extend(state["overrides"])
    return " ".join(lines)


def _narrate_with(narrator: Optional[Narrator]) -> Callable[[_GraphState], _GraphState]:
    def node(state: _GraphState) -> _GraphState:
        if narrator is not None:
            try:
                state["rationale"] = narrator(state)
                return state
            except Exception:
                # An LLM hiccup must never break the decision; degrade cleanly.
                pass
        state["rationale"] = _fallback_narrative(state)
        return state

    return node


def build_graph(narrator: Optional[Narrator] = None):
    """Compile the LangGraph state machine. Imported lazily on purpose."""
    from langgraph.graph import END, START, StateGraph

    graph = StateGraph(_GraphState)
    graph.add_node("assess", _assess)
    graph.add_node("apply_context", _apply_context)
    graph.add_node("narrate", _narrate_with(narrator))
    graph.add_edge(START, "assess")
    graph.add_edge("assess", "apply_context")
    graph.add_edge("apply_context", "narrate")
    graph.add_edge("narrate", END)
    return graph.compile()


def run(
    drift: DriftReport,
    costs: CostInputs,
    policy: Policy = Policy(),
    context: AgentContext = AgentContext(),
    narrator: Optional[Narrator] = None,
) -> AgentOutcome:
    """Execute the agent.

    Falls back to a direct node pipeline when LangGraph isn't installed, so the
    same logic is reachable in minimal environments. The node functions are the
    same objects the compiled graph uses — there is no second implementation to
    drift out of sync.
    """
    state: _GraphState = {
        "drift": drift,
        "costs": costs,
        "policy": policy,
        "context": context,
        "recommendation": None,
        "final_action": None,
        "overrides": [],
        "rationale": None,
    }

    try:
        compiled = build_graph(narrator)
        result = compiled.invoke(state)
    except ImportError:
        result = _narrate_with(narrator)(_apply_context(_assess(state)))

    rec = result["recommendation"]
    assert rec is not None and result["final_action"] is not None
    return AgentOutcome(
        recommendation=rec,
        final_action=result["final_action"],
        rationale=result["rationale"] or "",
        escalated=any(o.startswith("escalated") for o in result["overrides"]),
        overrides=result["overrides"],
    )

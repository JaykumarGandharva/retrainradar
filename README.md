# RetrainRadar

Cost-aware, agentic retraining decisions for production ML models.

Most teams retrain on a calendar ("every Sunday") or a bare drift threshold
("PSI > 0.2"). Both ignore the only question that matters in production:
**is retraining worth it right now?** RetrainRadar answers that by combining
distribution drift with the *economics* of acting, and wraps the decision in an
agent that accounts for operational context.

## What it does

Given a reference window (training data) and a current window (recent traffic),
it returns one of three actions with a money-grounded rationale:

| Action | When |
|---|---|
| `WAIT` | drift is noise, or retraining doesn't pay for itself yet |
| `RETRAIN` | drift is material **and** projected degradation exceeds retrain cost |
| `ALERT` | drift is severe but retraining is uneconomical — a human should look |

```
$ retrainradar-demo
cycle  severity  action    net ₹         rationale
--------------------------------------------------------------------------------
1      0.041     wait      -1,220        max drift below action threshold
2      0.402     retrain   31,999        ₹36,999 degradation vs ₹5,000 retrain
3      1.000     retrain   87,000        ₹92,000 degradation vs ₹5,000 retrain
```

## Why it's built this way

**The decision core is deterministic; the agent sits on top.** Drift detection,
the cost model, and the policy contain no LLM — they are pure, typed functions,
so behaviour is reproducible and fully unit-tested. The
[LangGraph](https://langchain-ai.github.io/langgraph/) agent adds what a
stateless policy can't see (freeze windows, repeated unactioned alerts) and
narrates the result. Crucially, **the agent may escalate or suppress an action
but never invents a `RETRAIN` the economics don't support** — the LLM is kept
out of the safety path.

**Severity and cost share one currency.** Drift detectors normalise every
statistic to a `[0, 1]` severity; the cost model maps that severity to expected
rupees lost from running a stale model for one more cycle. The policy compares
that against retrain cost, and also reports the **breakeven severity** — how
much more drift you can tolerate before acting.

**The core has zero runtime dependencies.** Drift, cost, decision, and agent
fallback are pure standard library. Web (`fastapi`) and LLM (`langgraph`) are
optional extras, so the library installs and tests cleanly anywhere, including
air-gapped CI without secrets.

## Architecture

```
drift/      reference vs current  -> per-feature severity  (PSI, KS)
cost/       severity + economics  -> degradation cost, net benefit, breakeven
decision/   drift + cost          -> WAIT | RETRAIN | ALERT  (deterministic)
agent/      decision + context    -> final action + rationale  (LangGraph)
api/        the above over HTTP    (FastAPI, optional)
```

Data flows one direction; each layer depends only on the one beneath it. The
API and agent are thin adapters over a core that knows nothing about them.

## Install & run

```bash
pip install -e .                 # core, zero deps
pip install -e ".[api,agent]"    # + HTTP service and LangGraph agent

retrainradar-demo                # standalone simulation, no server needed

uvicorn retrainradar.api.app:app --reload     # serve the API
# POST /evaluate with reference/current windows + cost inputs
```

Docker:

```bash
docker build -t retrainradar .
docker run -p 8000:8000 retrainradar      # runs as non-root, with healthcheck
```

## Testing

```bash
python -m unittest discover -s tests -v
```

35 tests cover the statistical edge cases (empty bins, tied samples, disjoint
supports), the cost/breakeven consistency, every decision branch, the agent's
context overrides and LLM-failure fallback, and the HTTP contract. API tests
skip automatically when the `api` extra isn't installed.

## Design notes & trade-offs

- **PSI + KS, not one detector.** PSI bins the data (blind to mass-preserving
  shifts); KS is bin-free but its p-value is meaningless on large samples, so we
  use its statistic. Different blind spots, surfaced together.
- **Linear severity→error mapping.** Deliberately simple and explicit — every
  term is something an ops team can estimate. A fitted degradation curve would
  be more accurate and far less auditable; that trade-off favours transparency
  here.
- **Sample-window scale assumed.** Binning uses a linear scan, fine for windows
  of thousands. At millions of points per feature, switch to a binary search /
  vectorised histogram — noted rather than prematurely optimised.

## License

MIT.

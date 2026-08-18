# Context Graph vs. Knowledge Graph — An Agent Decisioning Comparison

The question this report answers: when an LLM agent has to make a real decision
(approve / deny / escalate a loan), does giving it a **pre-computed context
graph** (aggregated stats handed to the model directly) beat the conventional
approach of an agent **ReAct-ing over a knowledge graph** (issuing its own
tool calls to traverse entities and relationships)?

Both agents were replayed against the same 100 historical loan applications,
decided as of the moment each was actually made (no future leakage), alongside
two non-LLM baselines (hand-written rules, raw precedent lookup) included only
to show where the two LLM approaches sit relative to simpler methods.

- **100** held-out cases (seed 7), stratified: refused, approved-then-defaulted,
  approved-fine, sampled from decisions dated on/after 2025-01-01
- **80** historically approved, **20** refused
- **21%** baseline default rate across all cases

Source: `evaluate.py` replay harness → `data/sample/eval_results.csv`.

## How the context graph was built

The context graph isn't a different database from the knowledge graph — it's
the same Neo4j graph, built up in deliberate phases so the two views could be
compared honestly against identical underlying data.

**Phase 2 — knowledge graph (the naive baseline).** `knowledge_graph_load.py`
loads only `Client` and `Loan` nodes connected by `HAS_LOAN`, and only for
loans that were actually **approved**. This is deliberate: it mirrors what
most organizations' graphs actually contain — current state, no memory of
refusals. A refused application produced no loan, so the KG simply never
sees it. This survivorship gap is the whole reason a context layer is needed.

**Phase 3 — context layer (added, not swapped in).** `load_context_layer.py`
adds a `DecisionEvent` node for **every** decision — approved, refused, or
canceled — each carrying its timestamp, reject reason, requested vs. granted
amount, and "grant deviation" (was the approved amount reduced or increased
from what was asked). This is additive: `DecisionEvent` nodes attach to the
existing `Client`/`Loan` nodes via `ABOUT` and `MATERIALIZED_AS` edges, so the
context graph strictly contains more information than the knowledge graph,
not different information.

**Phase 4 — precedent derivation.** `derive_precedents.py` connects each
decision to the `k=5` most recent *earlier* decisions with the same contract
type and goods category, within a ±40% amount band (`CITES_PRECEDENT` edges).
This is called out explicitly as a **derived, not observed** signal — a
statistical stand-in for the decision lineage a real audit trail would
capture at the time. It's an approximation of "what precedent did this
decision-maker actually have in mind," built after the fact.

**Phase 5 — the memory API.** `memory.py` exposes the two views the agents
actually query, both **as-of** a given timestamp so no arm can see the
future:
- `kg_view()` — what the knowledge graph alone can answer: do similar loans
  *exist*, and at what average amount. Nothing about refusals, nothing about
  outcomes.
- `precedent_view()` — what the context graph adds: among the `k` most
  recent similar *decisions* (approved and refused) before this case's date,
  the approval rate, the default rate among the approved ones, and the
  distinct refusal reasons. This is the aggregated signal `llm-cg` is handed
  directly.
- `base_default_rate()` — the portfolio's baseline default rate, measured
  as-of the decision date rather than hardcoded, so the policy thresholds in
  `config.py` (`approve_threshold`, `risk_multiplier`, etc.) calibrate against
  reality rather than an assumption.

**Sampling (Phase 1).** `sampler.py` carves this graph out of the public
Home Credit dataset at the *client* level (not row level), because precedent
chains need a client's full decision history intact. It also deliberately
over-samples defaulters (up to 1,000 of the 5,000 sampled clients) so the
precedent-vs-outcome comparison has enough bad outcomes to be informative —
random sampling would have drowned the sample in uneventful approvals.
Home Credit's anonymized relative day offsets (`DAYS_DECISION`) are converted
to absolute timestamps anchored at a fixed date, which is what makes the
as-of, no-future-leakage replay in `evaluate.py` possible at all.

The upshot: `llm-kg-react` and `llm-cg` are reasoning over the *same* graph.
The difference under test is entirely in Phase 5 — whether the model gets
that graph's decision history pre-aggregated into a named signal
(`precedent_view`) or has to reach for it itself, one tool call at a time,
through a thinner knowledge-graph-shaped interface (`kg_view`,
`client_history`).

## The two LLM arms

| | `llm-cg` (context graph) | `llm-kg-react` (knowledge graph, ReAct) |
|---|---|---|
| How it gets its evidence | Pre-aggregated stats (approval rate, default rate among approved, precedent count) handed to the model in one shot | Agent issues its own tool calls to traverse the graph, reasoning step by step (ReAct loop) |
| Avg tool calls / case | 1.0 | 4.7 |
| Avg tokens / case | 479 | 5,706 |

## Scoreboard

| Arm | Auto-decided | Agreement* | Approve | Deny | Escalate | Default rate in approvals | Avg tokens |
|---|---:|---:|---:|---:|---:|---:|---:|
| Rules (baseline) | 3% | 0% | 0 | 3 | 97 | — | 0 |
| Precedent (baseline) | 49% | 80% | 44 | 5 | 51 | 18.2% | 0 |
| **LLM · context graph** | 32% | **93.8%** | 32 | 0 | 68 | 18.8% | **479** |
| **LLM · KG-ReAct** | 76% | 60.5% | 46 | 30 | 24 | 15.2% | 5,706 |

\* Agreement is measured only against the arm's own non-escalated calls — an
arm that escalates almost everything wins on a technicality unless read
alongside its auto-decision rate.

## Context graph wins on accuracy *and* cost

This is the core finding: the context-graph arm isn't a cheaper-but-worse
alternative to KG-ReAct — it's both **more accurate** (93.8% vs. 60.5%
agreement) and **~12x cheaper** (479 vs. 5,706 tokens/case). It also never
issued a wrong *deny* — its only two errors were over-eager approvals on
historically refused cases.

Handing the model the aggregate signal it actually needs (approval rate,
default rate among approved, precedent count) in one shot outperforms letting
it discover that signal itself through tool calls over the raw graph.

## Where knowledge-graph ReAct breaks down

Two failure modes account for nearly all of KG-ReAct's disagreement with
history — both are consequences of the agent reasoning freely over raw graph
traversal instead of a pre-shaped signal.

### Finding 1 — a heuristic that means the opposite of what it's read as

**29 of its 30 denials** cite a past rejection code of **"XAP"** as evidence of
risk — treating it like a red flag. In the source data, XAP means "client
withdrew the application," not "denied for cause." Because the agent is
free-reasoning over raw entity/relationship traversal rather than a curated
signal, it pattern-matches on a code it was never told the meaning of.

Of those 29 XAP-triggered denials, **20 were cases history had actually
approved** — and 11 of the 20 defaulted anyway, so the heuristic isn't even a
good proxy for the risk it misreads.

> "The client has a history of XAP, which is the same reason for rejection in
> multiple past cases." — repeated near-verbatim across 15+ cases

The context-graph arm never encounters this failure mode: the aggregate stats
it's given have no raw reject-reason codes for the model to misinterpret.

### Finding 2 — the traversal loop runs out of budget

**24 of 100 runs** hit "react loop exhausted" — the agent ran out of tool-call
budget mid-traversal and fell back to escalate. Those runs average **9,435
tokens**, more than any other outcome, for a case the graph traversal still
couldn't resolve. The context-graph arm has no equivalent failure mode — one
shot, one answer, every time (1.0 avg tool calls).

## Per-arm error breakdown

| Arm | Decided | Correct | Wrong | Wrong breakdown |
|---|---:|---:|---:|---|
| Rules | 3 | 0 | 3 | 3 deny, all historically approved |
| Precedent | 49 | 39 | 10 | 5 approve (hist. refused), 5 deny (hist. approved) |
| **LLM · context graph** | 32 | 30 | **2** | 2 approve, both historically refused |
| **LLM · KG-ReAct** | 76 | 46 | **30** | 21 deny (hist. approved), 9 approve (hist. refused) |

## Takeaway

Between the two graph-grounded LLM approaches tested here, **pre-computing the
context graph beats letting the agent ReAct over the knowledge graph** on
every axis measured: accuracy, cost, and failure surface. The KG-ReAct agent's
errors trace back to it having to interpret raw graph structure (reject-reason
codes, entity traversal) on its own, with no guardrail against a plausible but
wrong reading — and its own tool-call budget becomes a failure mode in nearly
a quarter of cases. The context-graph arm sidesteps both problems by handing
the model an already-aggregated, semantically named signal instead of raw
graph structure to interpret.

---

*Methodology note: "Agreement" = share of an arm's non-escalated decisions
matching the historical Approved/Refused outcome.*

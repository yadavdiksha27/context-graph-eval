# Context Graph vs. Knowledge Graph

A small experiment in agent decisioning: does an LLM agent make better calls
when it's handed a **pre-aggregated context graph** (decision history,
outcomes, precedent stats) instead of a conventional **knowledge graph**
(entities + their current state, ReAct-style tool calls to traverse it)?

Full write-up of the results: [`analysis_report.md`](./analysis_report.md).

## Why this exists

Most organizational knowledge graphs answer "what exists" — a client has a
loan, a loan has an amount. They don't answer "what happened, and how did it
turn out" — this application was refused, that one was approved on an
exception, this client later defaulted. That second kind of information is
what actually informs a real approval decision, and it's usually invisible to
the graph because a refused application never became a durable entity in the
first place (no `Loan` node, no edge — nothing to traverse).

This project builds both versions of the same graph over the same data —
a **knowledge graph** that only knows about approved loans, and a **context
graph** that additionally captures every decision event (approved, refused,
canceled) with its outcome — and then puts an LLM agent on each, replayed
against real historical decisions, to see whether the richer context actually
changes decision quality, not just decision *vocabulary*.

## Data source

[Home Credit Default Risk](https://www.kaggle.com/c/home-credit-default-risk)
(Kaggle competition dataset, public). Raw files used:

| File | What it is |
|---|---|
| `application_train.csv` | One row per client: demographics, income, employment, and `TARGET` (1 = defaulted). |
| `previous_application.csv` | One row per prior loan application per client: contract type, requested/granted amount, approval/refusal, reject reason, goods category, and `DAYS_DECISION` (an anonymized relative offset). |
| `HomeCredit_columns_description.csv` | Column glossary shipped with the dataset. |

Raw CSVs are not committed to this repo (see `data/raw/` — gitignored, ~1.3GB).
Download them from Kaggle and place them there to reproduce the pipeline from
scratch.

## Pipeline

Everything lives in `scripts/`, numbered by phase. Each phase's docstring
explains its own reasoning; this is the map between them.

| Phase | Script | Produces |
|---|---|---|
| 1 | `sampler.py` | `data/sample/{clients,decisions}.csv` — a client-level sample of Home Credit, with anonymized relative days converted to absolute timestamps and an "exception" flag (granted amount ≠ requested amount) precomputed. |
| 2 | `knowledge_graph_load.py` | The **knowledge graph**: `Client` and `Loan` nodes, `HAS_LOAN` edges — approved loans only, deliberately naive. |
| 3 | `load_context_layer.py` | The **context layer**, added on top: a `DecisionEvent` node for every decision (approved, refused, canceled), linked to its `Client` and, if approved, to its `Loan`. |
| 4 | `derive_precedents.py` | `CITES_PRECEDENT` edges — each decision linked to the `k` most recent earlier decisions with the same contract type, goods category, and a similar amount. A derived approximation of decision lineage, not an observed one. |
| 5 | `memory.py` | The agent-facing query API: `kg_view()` (knowledge-graph-only signal), `precedent_view()` (context-graph signal — approval rate, default rate among approved, refusal reasons), `base_default_rate()`, `client_history()`. Every query is **as-of** a timestamp — no arm ever sees the future. |
| 6 | `agent.py` | The non-LLM decision arms: `decide_rules` (hard policy, no memory) and `decide_precedent` (policy + context-graph memory). Policy thresholds live in `config.py`. |
| 7a/7b | `agent_llm.py` | The two LLM arms: `decide_llm_cg` (context graph, aggregated stats in one shot) and `decide_llm_kg_react` (knowledge graph, ReAct tool-calling loop). Runs against a local Ollama model. |
| 7 | `evaluate.py` | The replay harness: builds a held-out, stratified test set from the sample, runs every arm against every case as-of the case's own decision date, and scores the results. |

`config.py` holds the policy knobs (hard amount limit, approval/deny
thresholds, precedent neighborhood size, risk multiplier) — these are risk
appetite, not derived facts, so they're kept in one place and versioned in
git rather than inferred from data.

## Running it

```
pip install -r requirements.txt   # neo4j driver, pandas, python-dotenv, requests
cp .env.example .env               # set NEO4J_URI / NEO4J_USER / NEO4J_PASSWORD, OLLAMA_MODEL

python scripts/sampler.py
python scripts/knowledge_graph_load.py
python scripts/load_context_layer.py
python scripts/derive_precedents.py

python scripts/evaluate.py --llm --n 100
```

Requires a running Neo4j instance and, for the LLM arms, a local
[Ollama](https://ollama.com) model.

## Results

See [`analysis_report.md`](./analysis_report.md) for the full comparison,
scoreboard, and failure-mode analysis. Headline: the context-graph arm beat
the knowledge-graph ReAct arm on both accuracy (93.8% vs. 60.5% agreement
with historical outcomes) and cost (~12x fewer tokens per decision).

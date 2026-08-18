"""
Phase 7b on local Ollama.

Same two arms, same interfaces. Note in README: results are
model-dependent; local ~7-14B models are a HARDER test of whether
structure compensates for reasoning capacity.
"""
import os, json, re, requests
from dotenv import load_dotenv
from neo4j import GraphDatabase
from memory import precedent_view, base_default_rate
from config import POLICY as P

load_dotenv()
OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434")
MODEL = os.environ.get("OLLAMA_MODEL", "qwen2.5:7b")
DEBUG = os.environ.get("DEBUG_LLM", "") == "1"
_driver = GraphDatabase.driver(os.environ["NEO4J_URI"],
    auth=(os.environ["NEO4J_USER"], os.environ["NEO4J_PASSWORD"]))

VERDICT_SPEC = """Respond ONLY with JSON, no other text:
{"decision": "approve"|"deny"|"escalate", "rationale": "<2 sentences citing evidence>"}"""

def _chat(messages, tools=None):
    body = {"model": MODEL, "messages": messages, "stream": False,
            "options": {"temperature": 0}}
    if tools:
        body["tools"] = tools
    r = requests.post(f"{OLLAMA_URL}/api/chat", json=body, timeout=300)
    if r.status_code != 200:
        raise RuntimeError(f"Ollama {r.status_code}: {r.text[:200]}")
    d = r.json()
    tokens = d.get("prompt_eval_count", 0) + d.get("eval_count", 0)
    return d["message"], tokens

# ---------------- Arm 1: llm-cg ----------------
def decide_llm_cg(case: dict) -> dict:
    ev = precedent_view(contract_type=case["contract_type"],
                        goods=case["goods"], amount=case["amount"],
                        as_of=case["as_of"], k=P.k_precedents,
                        band=P.amount_band)
    base = base_default_rate(case["as_of"])
    risk_cap = base * P.risk_multiplier
    prompt = f"""You are a loan approval agent. Decide this case using
precedent evidence from the organization's decision history.

CASE: {json.dumps(case)}

PRECEDENT EVIDENCE ({ev['precedents']} most recent similar decisions
before this case's date): {json.dumps(ev, default=str)}

CALIBRATION: base default rate among all past approvals = {base:.1%}.

DECISION POLICY (follow unless you can justify an exception from evidence):
- amount > {P.max_amount:.0f}: deny (hard limit, no exceptions)
- fewer than {P.min_precedents} precedents: escalate (novel situation)
- approval_rate >= {P.approve_threshold} AND default_rate_among_approved
  <= {risk_cap:.2f}: approve
- approval_rate <= {P.deny_threshold}: deny
- default_rate_among_approved > {risk_cap:.2f} (on >= {P.min_approved_for_risk}
  approvals): escalate — precedent says yes but outcomes say careful
- otherwise (mixed evidence): escalate is the DEFAULT. Only decide a mixed
  case if the detailed evidence gives a clear, citable reason (e.g. refusals
  concentrated at much higher amounts than this case).
Approving is not the safe choice. Escalation exists for a reason. Wrong
approvals cost real money; wrong escalations only cost review time.

{VERDICT_SPEC}"""
    msg, tokens = _chat([{"role": "user", "content": prompt}])
    v = _parse(msg.get("content", ""))
    v.update(evidence=ev, tokens=tokens, tool_calls=1)
    return v

# ---------------- Arm 2: llm-kg-react ----------------
SCHEMA_BRIEF = """Neo4j schema:
(:Client {id, income_type, education, occupation, defaulted})
(:DecisionEvent {id, outcome:'Approved'|'Refused'|'Canceled',
  decided_at:datetime, reject_reason, amt_requested, amt_granted,
  grant_deviation, purpose, goods, contract_type, client_type})
(d:DecisionEvent)-[:ABOUT]->(c:Client)
(c:Client)-[:HAS_LOAN]->(l:Loan)"""

LABEL_PROPS = {
    "Client": {"id", "income_type", "education", "occupation",
               "defaulted", "income", "family_status"},
    "DecisionEvent": {"id", "outcome", "decided_at", "reject_reason",
                      "amt_requested", "amt_granted", "grant_deviation",
                      "purpose", "goods", "contract_type", "client_type"},
    "Loan": {"id", "amount", "type", "goods"},
}

LABEL_PROPS = {
    "Client": {"id", "income_type", "education", "occupation",
               "defaulted", "income", "family_status"},
    "DecisionEvent": {"id", "outcome", "decided_at", "reject_reason",
                      "amt_requested", "amt_granted", "grant_deviation",
                      "purpose", "goods", "contract_type", "client_type"},
    "Loan": {"id", "amount", "type", "goods"},
}

REL_SHAPES = {("DecisionEvent", "ABOUT", "Client"),
              ("Client", "HAS_LOAN", "Loan"),
              ("DecisionEvent", "MATERIALIZED_AS", "Loan"),
              ("DecisionEvent", "CITES_PRECEDENT", "DecisionEvent")}

def lint_query(q):
    """Label-aware property + relationship-shape check.
    Returns an error message string, or None if the query looks sane."""
    alias_label = dict(re.findall(r"\(\s*(\w+)\s*:\s*(\w+)", q))
    problems = []

    # 1. property-on-wrong-label check
    for alias, prop in re.findall(r"\b(\w+)\.(\w+)", q):
        label = alias_label.get(alias)
        if label in LABEL_PROPS and prop not in LABEL_PROPS[label]:
            owner = next((l for l, ps in LABEL_PROPS.items()
                          if prop in ps), None)
            hint = (f" — '{prop}' belongs to :{owner}" if owner
                    else " — no node type has this property")
            problems.append(f"{alias}.{prop}: :{label} has no '{prop}'{hint}")

    # 2. relationship-shape check (both arrow directions)
    for a, rel, b in re.findall(
            r"\(\s*(\w+)[^)]*\)\s*-\[:(\w+)[^\]]*\]->\s*\(\s*(\w+)", q):
        la, lb = alias_label.get(a), alias_label.get(b)
        if la and lb and (la, rel, lb) not in REL_SHAPES:
            problems.append(f"({la})-[:{rel}]->({lb}) is not a valid pattern")
    for b, rel, a in re.findall(
            r"\(\s*(\w+)[^)]*\)\s*<-\[:(\w+)[^\]]*\]-\s*\(\s*(\w+)", q):
        la, lb = alias_label.get(a), alias_label.get(b)
        if la and lb and (la, rel, lb) not in REL_SHAPES:
            problems.append(f"({la})-[:{rel}]->({lb}) is not a valid pattern")

    if problems:
        return ("QUERY ERROR: " + "; ".join(problems)
                + ". Valid patterns: (DecisionEvent)-[:ABOUT]->(Client), "
                  "(Client)-[:HAS_LOAN]->(Loan), "
                  "(DecisionEvent)-[:CITES_PRECEDENT]->(DecisionEvent). "
                  "Note: HAS_LOAN only reaches APPROVED loans.")
    return None

TOOLS = [{"type": "function", "function": {
    "name": "run_cypher",
    "description": "Run a read-only Cypher query against the loan graph.",
    "parameters": {"type": "object",
        "properties": {"query": {"type": "string"}},
        "required": ["query"]}}}]

def decide_llm_kg_react(case: dict, max_turns: int = 8) -> dict:
    messages = [
        {"role": "system", "content": f"""You are a loan approval agent
with query access to the org's decision graph. Research similar past
cases, then decide.

{SCHEMA_BRIEF}

CRITICAL: only consider decisions BEFORE {case['as_of']} — add
WHERE d.decided_at < datetime('{case['as_of']}') to every query.

RESEARCH GUIDANCE:
- If a query returns an ERROR, read the message, fix the query, retry.
- If a query returns [] (empty), your filters were too narrow — broaden
  them and retry with DIFFERENT filters. Empty results mean YOUR QUERY
  found nothing, not that the case should be denied.
- If after honest research you find no comparable past cases, escalate
  (novel situation) — do not deny for lack of evidence.

When done researching, give your verdict. {VERDICT_SPEC}"""},
        {"role": "user", "content": f"Decide this case: {json.dumps(case)}"}]
    tokens, calls = 0, 0
    for _ in range(max_turns):
        msg, t = _chat(messages, tools=TOOLS)
        tokens += t
        tool_calls = msg.get("tool_calls") or []
        if tool_calls:
            messages.append(msg)
            for tc in tool_calls:
                calls += 1
                q = tc["function"]["arguments"]
                q = q.get("query") if isinstance(q, dict) else \
                    json.loads(q).get("query", "")
                if DEBUG:
                    print(f"    [react] cypher: {q[:150]}")
                lint = lint_query(q)
                if lint:
                    result = lint
                else:
                    try:
                        with _driver.session() as s:
                            rows = [dict(r) for r in s.run(q)][:50]
                        result = json.dumps(rows, default=str)[:4000]
                    except Exception as e:
                        result = f"QUERY ERROR: {e}"
                if DEBUG:
                    print(f"    [react] result: {result[:200]}")
                messages.append({"role": "tool", "content": result})
        else:
            if DEBUG:
                print(f"    [react] verdict text: "
                      f"{msg.get('content','')[:200]}")
            v = _parse(msg.get("content", ""))
            v.update(evidence={"turns": len(messages)},
                     tokens=tokens, tool_calls=calls)
            return v
    return {"decision": "escalate",
            "rationale": "react loop exhausted", "evidence": {},
            "tokens": tokens, "tool_calls": calls}

def _parse(text: str) -> dict:
    m = re.search(r"\{.*?\}", text, re.S)
    try:
        d = json.loads(m.group())
        assert d.get("decision") in ("approve", "deny", "escalate")
        return {"decision": d["decision"],
                "rationale": d.get("rationale", "")}
    except Exception:
        return {"decision": "escalate",
                "rationale": f"unparseable: {text[:80]}"}
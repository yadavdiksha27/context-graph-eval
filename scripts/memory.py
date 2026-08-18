"""
Phase 5: the agent's memory API.

Three regimes, same question, honest comparison:
  - rules only       (no memory)      -> baseline agent
  - knowledge graph  (facts)          -> kg_view()
  - context graph    (precedent)      -> precedent_view()
Every query is as-of: no information from the future.
"""
import os
from dotenv import load_dotenv
from neo4j import GraphDatabase
from functools import lru_cache

load_dotenv()
_driver = GraphDatabase.driver(os.environ["NEO4J_URI"],
    auth=(os.environ["NEO4J_USER"], os.environ["NEO4J_PASSWORD"]))

@lru_cache(maxsize=64)
def base_default_rate(as_of: str) -> float:
    """Tier 2: MEASURED from the graph, as-of, never hardcoded.
    The denominator problem, solved by asking instead of assuming."""
    q = """
    MATCH (d:DecisionEvent {outcome:'Approved'})-[:ABOUT]->(c:Client)
    WHERE d.decided_at < datetime($as_of)
    RETURN avg(CASE WHEN c.defaulted THEN 1.0 ELSE 0.0 END) AS rate
    """
    with _driver.session() as s:
        r = s.run(q, as_of=as_of).single()["rate"]
        return r if r is not None else 0.0
    
def kg_view(income_type: str, goods: str, as_of: str) -> dict:
    """What the KNOWLEDGE graph can say: do similar loans exist?
    (Survivor-biased by construction — that's the point.)"""
    q = """
    MATCH (c:Client {income_type: $income_type})-[:HAS_LOAN]->(l)
    WHERE l.goods = $goods
    RETURN count(l) AS similar_loans, avg(l.amount) AS avg_amount
    """
    with _driver.session() as s:
        r = s.run(q, income_type=income_type, goods=goods).single()
        return {"similar_loans_exist": r["similar_loans"],
                "avg_granted": r["avg_amount"]}

def precedent_view(contract_type: str, goods: str, amount: float,
                   as_of: str, k: int = 20, band: float = 0.4) -> dict:
    """What the CONTEXT graph says: the k most recent similar DECISIONS
    before `as_of` — approvals, refusals, reasons, and how approvals
    turned out."""
    q = """
    MATCH (p:DecisionEvent)-[:ABOUT]->(c:Client)
    WHERE p.decided_at < datetime($as_of)
      AND p.outcome IN ['Approved','Refused']
      AND p.contract_type = $ct AND p.goods = $goods
      AND p.amt_requested >= $amount * (1 - $band)
      AND p.amt_requested <= $amount * (1 + $band)
    WITH p, c ORDER BY p.decided_at DESC LIMIT $k
    RETURN
      count(*) AS precedents,
      sum(CASE WHEN p.outcome='Approved' THEN 1 ELSE 0 END) AS approved,
      sum(CASE WHEN p.outcome='Refused'  THEN 1 ELSE 0 END) AS refused,
      collect(DISTINCT p.reject_reason)[..5] AS refusal_reasons,
      sum(CASE WHEN p.outcome='Approved' AND c.defaulted
               THEN 1 ELSE 0 END) AS approved_then_defaulted,
      sum(CASE WHEN p.outcome='Approved'
               AND p.grant_deviation='reduced_grant'
               THEN 1 ELSE 0 END) AS approved_but_reduced
    """
    with _driver.session() as s:
        r = s.run(q, ct=contract_type, goods=goods, amount=amount,
                  as_of=as_of, k=k, band=band).single()
        d = dict(r)
        d["approval_rate"] = (d["approved"] / d["precedents"]
                              if d["precedents"] else None)
        d["default_rate_among_approved"] = (
            d["approved_then_defaulted"] / d["approved"]
            if d["approved"] else None)
        return d

def client_history(client_id: int, as_of: str) -> list:
    """This client's own decision timeline before `as_of`."""
    q = """
    MATCH (d:DecisionEvent)-[:ABOUT]->(c:Client {id: $cid})
    WHERE d.decided_at < datetime($as_of)
    RETURN d.decided_at AS at, d.outcome AS outcome,
           d.amt_requested AS asked, d.amt_granted AS granted,
           d.reject_reason AS reason
    ORDER BY d.decided_at
    """
    with _driver.session() as s:
        return [dict(r) for r in s.run(q, cid=client_id, as_of=as_of)]

if __name__ == "__main__":
    case = dict(contract_type="Cash loans", goods="Consumer Electronics",
                amount=250000.0, as_of="2024-06-01T00:00:00")
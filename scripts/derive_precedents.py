"""
— Phase 4: reconstruct decision lineage.

For each Approved/Refused decision, link to k=5 most recent EARLIER
decisions with the same contract type + goods and similar amount.
This edge is DERIVED — a statistical stand-in for what real
instrumentation would capture at decision time. Say so in the README.
"""
import os
from dotenv import load_dotenv
from neo4j import GraphDatabase

load_dotenv()
driver = GraphDatabase.driver(os.environ["NEO4J_URI"],
    auth=(os.environ["NEO4J_USER"], os.environ["NEO4J_PASSWORD"]))

K = 5
AMOUNT_BAND = 0.4   # ±40%

QUERY = """
MATCH (d:DecisionEvent)
WHERE d.outcome IN ['Approved','Refused'] AND d.amt_requested > 0
CALL (d) {
    MATCH (p:DecisionEvent)
    WHERE p.outcome IN ['Approved','Refused']
      AND p.decided_at < d.decided_at
      AND p.contract_type = d.contract_type
      AND p.goods = d.goods
      AND p.amt_requested >= d.amt_requested * (1 - $band)
      AND p.amt_requested <= d.amt_requested * (1 + $band)
    ORDER BY p.decided_at DESC
    LIMIT $k
    RETURN collect(p) AS precedents
}
UNWIND precedents AS p
MERGE (d)-[:CITES_PRECEDENT]->(p)
"""

with driver.session() as s:
    print("Deriving precedent edges (this is the slow one — a few minutes)...")
    result = s.run(QUERY, band=AMOUNT_BAND, k=K)
    summary = result.consume()
    print("Edges created:", summary.counters.relationships_created)

    stats = s.run("""
    MATCH (d:DecisionEvent)
    WHERE d.outcome IN ['Approved','Refused']
    OPTIONAL MATCH (d)-[r:CITES_PRECEDENT]->()
    WITH d, count(r) AS cites
    RETURN avg(cites) AS avg_precedents,
           sum(CASE WHEN cites = 0 THEN 1 ELSE 0 END) AS orphans,
           count(*) AS total
    """).single()
    print(f"Avg precedents/decision: {stats['avg_precedents']:.2f} | "
          f"orphans (no precedent found): {stats['orphans']} / {stats['total']}")
driver.close()
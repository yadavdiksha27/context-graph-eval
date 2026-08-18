"""
 Phase 3: the CONTEXT layer.

Every decision — approved, refused, canceled — becomes a DecisionEvent
node with a timestamp, a reason code, and its grant deviation.
The 14,198 invisible decisions materialize. We ADD to the existing KG,
we don't replace it: context complements knowledge.
"""
import os
import pandas as pd
from dotenv import load_dotenv
from neo4j import GraphDatabase

load_dotenv()
driver = GraphDatabase.driver(os.environ["NEO4J_URI"],
    auth=(os.environ["NEO4J_USER"], os.environ["NEO4J_PASSWORD"]))

decisions = pd.read_csv("data/sample/decisions.csv")
clients = pd.read_csv("data/sample/clients.csv")

def run_batched(query, rows, batch=1000):
    with driver.session() as s:
        for i in range(0, len(rows), batch):
            s.run(query, rows=rows[i:i + batch])
            print(f"  {min(i + batch, len(rows))}/{len(rows)}", end="\r")
    print()

with driver.session() as s:
    s.run("CREATE CONSTRAINT decision_id IF NOT EXISTS "
          "FOR (d:DecisionEvent) REQUIRE d.id IS UNIQUE")
    # index for the temporal queries coming in Phase 5
    s.run("CREATE INDEX decision_time IF NOT EXISTS "
          "FOR (d:DecisionEvent) ON (d.decided_at)")

print("Loading decision events (ALL of them, refusals included)...")
run_batched("""
UNWIND $rows AS r
MERGE (d:DecisionEvent {id: r.SK_ID_PREV})
SET d.outcome        = r.NAME_CONTRACT_STATUS,
    d.decided_at     = datetime(r.decided_at),
    d.reject_reason  = r.CODE_REJECT_REASON,
    d.amt_requested  = r.AMT_APPLICATION,
    d.amt_granted    = r.AMT_CREDIT,
    d.grant_deviation = r.exception_kind,
    d.purpose        = r.NAME_CASH_LOAN_PURPOSE,
    d.goods          = r.NAME_GOODS_CATEGORY,
    d.contract_type  = r.NAME_CONTRACT_TYPE,
    d.client_type    = r.NAME_CLIENT_TYPE
WITH d, r
MATCH (c:Client {id: r.SK_ID_CURR})
MERGE (d)-[:ABOUT]->(c)
""", decisions.assign(
        decided_at=pd.to_datetime(decisions.decided_at)
                     .dt.strftime("%Y-%m-%dT%H:%M:%S"))
     .where(decisions.notna(), None).to_dict("records"))

print("Linking approved decisions to their Loan entities...")
with driver.session() as s:
    s.run("""
    MATCH (d:DecisionEvent {outcome: 'Approved'}), (l:Loan {id: d.id})
    MERGE (d)-[:MATERIALIZED_AS]->(l)
    """)

print("Attaching downstream outcome (default flag) to clients...")
run_batched("""
UNWIND $rows AS r
MATCH (c:Client {id: r.SK_ID_CURR})
SET c.defaulted = r.TARGET = 1
""", clients[["SK_ID_CURR", "TARGET"]].to_dict("records"))

with driver.session() as s:
    print(s.run("MATCH (n) RETURN labels(n)[0] AS label, count(*) AS c").data())
    print(s.run("MATCH (d:DecisionEvent) RETURN d.outcome, count(*) AS c").data())
driver.close()
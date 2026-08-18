"""
 Phase 2: the KNOWLEDGE graph only.

Deliberately naive: entities + current state, no decision events.
We load Clients and their granted Loans. This is what most orgs have.
"""
import os
import pandas as pd
from dotenv import load_dotenv
from neo4j import GraphDatabase

load_dotenv()
driver = GraphDatabase.driver(
    os.environ["NEO4J_URI"],
    auth=(os.environ["NEO4J_USER"], os.environ["NEO4J_PASSWORD"]))

clients = pd.read_csv("data/sample/clients.csv")
decisions = pd.read_csv("data/sample/decisions.csv")

# KG worldview: only things that EXIST. A refused application produced no loan, so the KG simply... doesn't see it. Remember this.
loans = decisions[decisions.NAME_CONTRACT_STATUS == "Approved"].copy()

def run_batched(query, rows, batch=1000):
    with driver.session() as s:
        for i in range(0, len(rows), batch):
            s.run(query, rows=rows[i:i + batch])
            print(f"  {min(i + batch, len(rows))}/{len(rows)}", end="\r")
    print()

with driver.session() as s:
    s.run("CREATE CONSTRAINT client_id IF NOT EXISTS "
          "FOR (c:Client) REQUIRE c.id IS UNIQUE")
    s.run("CREATE CONSTRAINT loan_id IF NOT EXISTS "
          "FOR (l:Loan) REQUIRE l.id IS UNIQUE")

print("Loading clients...")
run_batched("""
UNWIND $rows AS r
MERGE (c:Client {id: r.SK_ID_CURR})
SET c.income = r.AMT_INCOME_TOTAL,
    c.income_type = r.NAME_INCOME_TYPE,
    c.education = r.NAME_EDUCATION_TYPE,
    c.family_status = r.NAME_FAMILY_STATUS,
    c.occupation = r.OCCUPATION_TYPE
""", clients.where(clients.notna(), None).to_dict("records"))

print("Loading loans + HAS_LOAN...")
run_batched("""
UNWIND $rows AS r
MERGE (l:Loan {id: r.SK_ID_PREV})
SET l.amount = r.AMT_CREDIT,
    l.type = r.NAME_CONTRACT_TYPE,
    l.goods = r.NAME_GOODS_CATEGORY
WITH l, r
MATCH (c:Client {id: r.SK_ID_CURR})
MERGE (c)-[:HAS_LOAN]->(l)
""", loans.where(loans.notna(), None).to_dict("records"))

with driver.session() as s:
    n = s.run("MATCH (n) RETURN labels(n)[0] AS l, count(*) AS c").data()
    print("Node counts:", n)
driver.close()
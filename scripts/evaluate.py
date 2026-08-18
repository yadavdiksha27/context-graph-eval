"""
Phase 7a: the evaluation harness.

Replays held-out historical decisions through each agent regime,
with as_of = the decision's own timestamp (no future leakage).

Arms today: rules, precedent. LLM arms plug in via the same interface
in Phase 7b: an arm is any fn(case) -> {"decision", "rationale", ...}.
"""
import json
import pandas as pd
from agent import decide_rules, decide_precedent
import argparse
N_TEST = 300
SEED = 7
ap = argparse.ArgumentParser()
ap.add_argument("--llm", action="store_true", help="include LLM arms")
ap.add_argument("--n", type=int, default=N_TEST, help="number of test cases")
args = ap.parse_args()


# ---- 1. Build the test set from the sample (not the graph: we need
#         rows the agent will NOT see via as_of anyway, plus TARGET) ----
decisions = pd.read_csv("data/sample/decisions.csv",
                        parse_dates=["decided_at"])
clients = pd.read_csv("data/sample/clients.csv")[["SK_ID_CURR", "TARGET"]]
d = decisions.merge(clients, on="SK_ID_CURR")

pool = d[(d.decided_at >= "2025-01-01") &
         (d.NAME_CONTRACT_STATUS.isin(["Approved", "Refused"])) &
         (d.AMT_APPLICATION > 0)].copy()

# stratify: refused, approved-then-defaulted, approved-fine
refused   = pool[pool.NAME_CONTRACT_STATUS == "Refused"]
bad_appr  = pool[(pool.NAME_CONTRACT_STATUS == "Approved") & (pool.TARGET == 1)]
good_appr = pool[(pool.NAME_CONTRACT_STATUS == "Approved") & (pool.TARGET == 0)]

test = pd.concat([
    refused.sample(min(100, len(refused)), random_state=SEED),
    bad_appr.sample(min(60, len(bad_appr)), random_state=SEED),
    good_appr.sample(min(N_TEST, len(good_appr)), random_state=SEED),
]).sample(frac=1, random_state=SEED).head(N_TEST)

print(f"Test set: {len(test)} cases | "
      f"refused: {(test.NAME_CONTRACT_STATUS=='Refused').sum()}, "
      f"approved-defaulted: {((test.NAME_CONTRACT_STATUS=='Approved')&(test.TARGET==1)).sum()}, "
      f"approved-ok: {((test.NAME_CONTRACT_STATUS=='Approved')&(test.TARGET==0)).sum()}")

ARMS = {"rules": decide_rules, "precedent": decide_precedent}
ARMS = {"rules": decide_rules, "precedent": decide_precedent}
if args.llm:
    from agent_llm import decide_llm_cg, decide_llm_kg_react
    ARMS["llm-cg"] = decide_llm_cg
    ARMS["llm-kg-react"] = decide_llm_kg_react

test = test.head(args.n)
print(f"Arms: {list(ARMS)} | cases: {len(test)}")

# ---- 2. Replay ----
rows = []
for i, r in enumerate(test.itertuples(), 1):
    case = dict(contract_type=r.NAME_CONTRACT_TYPE,
                goods=r.NAME_GOODS_CATEGORY,
                amount=float(r.AMT_APPLICATION),
                as_of=r.decided_at.strftime("%Y-%m-%dT%H:%M:%S"))
    for arm, fn in ARMS.items():
        v = fn(case)
        rows.append(dict(case_id=r.SK_ID_PREV, arm=arm,
                         decision=v["decision"],
                         historical=r.NAME_CONTRACT_STATUS.lower(),
                         defaulted=bool(r.TARGET),
                         rationale=v["rationale"],
                        tokens=v.get("tokens", 0),
                        tool_calls=v.get("tool_calls", 0)))
    if i % 25 == 0:
        print(f"  {i}/{len(test)}")

res = pd.DataFrame(rows)
res.to_csv("data/sample/eval_results.csv", index=False)

# ---- 3. The scoreboard ----
def scoreboard(g):
    n = len(g)
    approved = g[g.decision == "approve"]
    denied   = g[g.decision == "deny"]
    return pd.Series({
        "escalation_rate": (g.decision == "escalate").mean(),
        "auto_decided": 1 - (g.decision == "escalate").mean(),
        "default_rate_in_approvals": (approved.defaulted.mean()
                                      if len(approved) else float("nan")),
        "agree_with_history": ((g.decision == "approve") & (g.historical == "approved")
                             | (g.decision == "deny") & (g.historical == "refused")
                              ).sum() / max((g.decision != "escalate").sum(), 1),
        "n_approve": len(approved), "n_deny": len(denied),
        "n_escalate": (g.decision == "escalate").sum(),
        "avg_tokens": g.tokens.mean(),
        "avg_tool_calls": g.tool_calls.mean(),
    })

print("\n=== SCOREBOARD ===")
print(res.groupby("arm").apply(scoreboard, include_groups=False)
        .round(3).to_string())

# baseline for context: default rate among ALL
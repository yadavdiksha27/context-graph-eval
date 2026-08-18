"""
Phase 6: the precedent-aware approval agent.

Three regimes, one interface:
  --mode rules      : hard policy only (no memory)
  --mode precedent  : policy + context-graph memory
  --mode llm        : same memory, LLM reasons over it (Phase 6b)

The decision contract: every verdict returns (decision, rationale, evidence).
An agent that can't show its evidence is just vibes with extra steps.
"""
import argparse, json
from memory import precedent_view, client_history
from config import POLICY as P
from memory import precedent_view, base_default_rate

# ---- the org's written policy (deliberately blunt, like real ones) ----
MAX_AMOUNT = 1_000_000
HARD_FLOOR_PRECEDENTS = 3        # below this → novel situation → human
APPROVE_THRESHOLD = 0.65         # precedent approval rate to auto-approve
DENY_THRESHOLD = 0.30            # below this → auto-deny
RISK_CAP = 0.25                  # default rate among approved precedents

def decide_rules(case: dict) -> dict:
    """No memory. The written rulebook, applied literally."""
    if case["amount"] > MAX_AMOUNT:
        return _verdict("deny", "exceeds hard limit", {})
    # The rulebook covers the obvious; everything else it can't judge.
    return _verdict("escalate", "no rule covers this case", {})

def decide_precedent(case: dict) -> dict:
    ev = precedent_view(contract_type=case["contract_type"],
                        goods=case["goods"], amount=case["amount"],
                        as_of=case["as_of"],
                        k=P.k_precedents, band=P.amount_band)

    if case["amount"] > P.max_amount:
        return _verdict("deny", "exceeds hard limit", ev)
    if ev["precedents"] < P.min_precedents:
        return _verdict("escalate",
            f"only {ev['precedents']} precedents — novel situation", ev)

    rate = ev["approval_rate"]
    risk = ev["default_rate_among_approved"]
    base = base_default_rate(case["as_of"])
    risk_cap = base * P.risk_multiplier
    risky = (risk is not None
             and ev["approved"] >= P.min_approved_for_risk
             and risk > risk_cap)

    if rate >= P.approve_threshold and not risky:
        return _verdict("approve",
            f"{ev['approved']}/{ev['precedents']} similar approved; "
            f"neighborhood default {_pct(risk)} vs base {_pct(base)}", ev)
    if rate <= P.deny_threshold:
        return _verdict("deny",
            f"only {ev['approved']}/{ev['precedents']} similar approved; "
            f"reasons: {ev['refusal_reasons']}", ev)
    if risky:
        return _verdict("escalate",
            f"outcomes say careful: neighborhood default {_pct(risk)} "
            f"> {P.risk_multiplier}x base ({_pct(base)}) "
            f"on {ev['approved']} approvals", ev)
    return _verdict("escalate", f"mixed precedent ({rate:.0%} approval)", ev)

def _pct(x):
    return "n/a" if x is None else f"{x:.0%}"

def _verdict(decision, rationale, evidence):
    return {"decision": decision, "rationale": rationale,
            "evidence": evidence}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["rules", "precedent"], default="precedent")
    ap.add_argument("--contract-type", default="Consumer loans")
    ap.add_argument("--goods", default="Consumer Electronics")
    ap.add_argument("--amount", type=float, default=85000)
    ap.add_argument("--as-of", default="2024-06-01T00:00:00")
    a = ap.parse_args()
    case = dict(contract_type=a.contract_type, goods=a.goods,
                amount=a.amount, as_of=a.as_of)
    fn = decide_rules if a.mode == "rules" else decide_precedent
    print(json.dumps(fn(case), indent=2, default=str))
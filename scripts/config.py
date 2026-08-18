"""
Tier 1: POLICY choices.

These numbers are risk appetite, not facts. No dataset can set them;
a human owns each one. Change log lives in git history — which makes
this file our poor-man's PolicyVersion node.
"""
from dataclasses import dataclass

@dataclass(frozen=True)
class Policy:
    # Hard limits (compliance-style, non-negotiable)
    max_amount: float = 1_000_000        # above this: always deny

    # Precedent sufficiency
    min_precedents: int = 3              # fewer -> novel -> escalate
    k_precedents: int = 40               # neighborhood size for rates
    amount_band: float = 0.4             # ±40% = "similar amount"

    # Decision thresholds
    approve_threshold: float = 0.65      # neighborhood approval rate to auto-approve
    deny_threshold: float = 0.30         # below this: auto-deny

    # Outcome-risk guard (RELATIVE to measured base rate — Tier 2 fix)
    risk_multiplier: float = 1.5         # escalate if neighborhood default
                                         # rate > 1.5x the base rate
    min_approved_for_risk: int = 8       # don't trust rates on tiny samples

POLICY = Policy()
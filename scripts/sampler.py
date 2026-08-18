"""
Carve a graph-ready sample out of Home Credit.

Sampling unit = CLIENT (not row), because precedent chains need
complete decision histories. We also convert anonymized relative
time (DAYS_DECISION) into real timestamps, and pre-compute the
exception signal (granted != requested).
"""

import pandas as pd
from pathlib import Path

RAW = Path("data/raw")
OUT = Path("data/sample")
OUT.mkdir(parents=True, exist_ok=True)

N_CLIENTS = 5000
MIN_HISTORY = 3            # a client must have >= 3 past decisions
ANCHOR = pd.Timestamp("2026-01-01")   # "day zero" for converting DAYS_DECISION
SEED = 42

# ---- 1. Load only the columns we need (memory discipline) ----
prev_cols = [
    "SK_ID_PREV", "SK_ID_CURR", "NAME_CONTRACT_TYPE", "AMT_APPLICATION",
    "AMT_CREDIT", "NAME_CASH_LOAN_PURPOSE", "NAME_CONTRACT_STATUS",
    "DAYS_DECISION", "CODE_REJECT_REASON", "NAME_CLIENT_TYPE",
    "NAME_GOODS_CATEGORY", "NAME_PORTFOLIO", "NAME_YIELD_GROUP",
    "NAME_PRODUCT_TYPE", "CNT_PAYMENT",
]
prev = pd.read_csv(RAW / "previous_application.csv", usecols=prev_cols)

app_cols = [
    "SK_ID_CURR", "TARGET", "AMT_INCOME_TOTAL", "AMT_CREDIT",
    "NAME_INCOME_TYPE", "NAME_EDUCATION_TYPE", "NAME_FAMILY_STATUS",
    "DAYS_BIRTH", "DAYS_EMPLOYED", "OCCUPATION_TYPE",
]
apps = pd.read_csv(RAW / "application_train.csv", usecols=app_cols)

# ---- 2. Eligible clients: enough history AND present in application_train ----
hist_counts = prev.groupby("SK_ID_CURR").size()
eligible = hist_counts[hist_counts >= MIN_HISTORY].index
eligible = apps[apps["SK_ID_CURR"].isin(eligible)]

# ---- 3. Stratified pick: force representation of the interesting minority ----
# Random sampling would drown us in "all approvals, repaid fine" clients.
# We deliberately over-weight defaulters (TARGET=1) so precedent-vs-outcome
# analysis has signal to work with.
defaulters   = eligible[eligible.TARGET == 1].sample(
                   min(1000, (eligible.TARGET == 1).sum()), random_state=SEED)
non_default  = eligible[eligible.TARGET == 0].sample(
                   N_CLIENTS - len(defaulters), random_state=SEED)
clients = pd.concat([defaulters, non_default])

# ---- 4. Keep the FULL decision history of every sampled client ----
sample_prev = prev[prev["SK_ID_CURR"].isin(clients["SK_ID_CURR"])].copy()

# ---- 5. Manufacture real timestamps from relative days ----
# DAYS_DECISION = days before the current application (negative).
# decided_at = ANCHOR + DAYS_DECISION  → e.g. -730 becomes ~Jan 2024.
sample_prev["decided_at"] = ANCHOR + pd.to_timedelta(
    sample_prev["DAYS_DECISION"], unit="D")

# ---- 6. Derive the exception flag (the context-graph signal) ----
# Only meaningful for approvals; 1% tolerance absorbs rounding/fees.
approved = sample_prev["NAME_CONTRACT_STATUS"] == "Approved"
ratio = sample_prev["AMT_CREDIT"] / sample_prev["AMT_APPLICATION"]
sample_prev["was_exception"] = approved & (
    (ratio < 0.99) | (ratio > 1.01)) & sample_prev["AMT_APPLICATION"].gt(0)
sample_prev["exception_kind"] = "none"
sample_prev.loc[sample_prev.was_exception & (ratio < 0.99), "exception_kind"] = "reduced_grant"
sample_prev.loc[sample_prev.was_exception & (ratio > 1.01), "exception_kind"] = "increased_grant"

# ---- 7. Save + report ----
clients.to_csv(OUT / "clients.csv", index=False)
sample_prev.to_csv(OUT / "decisions.csv", index=False)

print(f"clients: {len(clients)}  (defaulters: {clients.TARGET.sum()})")
print(f"decision events: {len(sample_prev)}")
print("\nstatus mix:")
print(sample_prev.NAME_CONTRACT_STATUS.value_counts(normalize=True).round(3).to_string())
print("\nexceptions among approvals:")
print(sample_prev[approved].exception_kind.value_counts(normalize=True).round(3).to_string())
print("\nreject reasons (refused only):")
print(sample_prev[sample_prev.NAME_CONTRACT_STATUS == 'Refused']
      .CODE_REJECT_REASON.value_counts().to_string())
print("\ntime span:", sample_prev.decided_at.min().date(),
      "→", sample_prev.decided_at.max().date())
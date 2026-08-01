"""Central configuration for paths, columns, and training constants.

Regulatory note on feature selection
------------------------------------
ECOA / Regulation B (12 CFR 1002.6) prohibits basing a credit decision on sex
or marital status. Both columns exist in the source data and are deliberately
EXCLUDED from `FEATURES`; they are retained only as `FAIRNESS_SLICES` so the
model can be audited for disparate impact it must never be allowed to learn
directly. Age and education are permitted in an empirically derived,
statistically sound scoring system, so they are modelled and audited.
"""

from __future__ import annotations

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "data"
RAW_XLS = DATA_DIR / "raw" / "default of credit card clients.xls"
ARTIFACT_DIR = REPO_ROOT / "artifacts"

MODEL_PATH = ARTIFACT_DIR / "model.joblib"
CALIBRATOR_PATH = ARTIFACT_DIR / "calibrator.joblib"
BASELINE_PATH = ARTIFACT_DIR / "baseline.joblib"
METRICS_PATH = ARTIFACT_DIR / "metrics.json"
DRIFT_REF_PATH = ARTIFACT_DIR / "drift_reference.json"
FAIRNESS_PATH = ARTIFACT_DIR / "fairness.json"
SAMPLE_APPLICANTS_PATH = ARTIFACT_DIR / "sample_applicants.json"

# MLflow 3 retired the filesystem store; SQLite is the supported local backend.
MLFLOW_URI = f"sqlite:///{(REPO_ROOT / 'mlflow.db').as_posix()}"

TARGET = "default_next_month"
RANDOM_STATE = 42
TEST_SIZE = 0.15
VAL_SIZE = 0.15

# Six months of history: PAY_0 is the most recent month, PAY_6 the oldest.
PAY_COLS = ["PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]
BILL_COLS = [f"BILL_AMT{i}" for i in range(1, 7)]
PAY_AMT_COLS = [f"PAY_AMT{i}" for i in range(1, 7)]

NUMERIC_COLS = [
    "limit_bal",
    "age",
    # Delinquency profile
    "delinq_current",
    "delinq_max",
    "delinq_months",
    "delinq_trend",
    "months_since_delinq",
    # Utilization profile
    "util_current",
    "util_mean",
    "util_max",
    "util_trend",
    "util_volatility",
    # Repayment behaviour
    "pay_ratio_mean",
    "pay_ratio_min",
    "zero_payment_months",
    "full_payment_months",
    "payment_to_limit_mean",
    # Balance dynamics
    "bill_growth",
    "avg_bill",
]

CATEGORICAL_COLS = [
    "education",
    "revolver_type",
]

FEATURES = NUMERIC_COLS + CATEGORICAL_COLS

# Protected / sensitive attributes: audited, never modelled.
FAIRNESS_SLICES = ["sex", "marriage", "age_bucket", "education"]

# Cost model for threshold selection. Charging off a defaulted account costs
# far more than declining a marginal good applicant, so a false negative
# (approving a defaulter) is weighted ~4x a false positive.
COST_FN = 4.0
COST_FP = 1.0

# Adverse-action reason codes (ECOA requires the principal reasons for denial).
REASON_CODES = {
    "delinq_current": "Recent payment(s) past due on this account",
    "delinq_max": "Severity of past delinquency on this account",
    "delinq_months": "Number of months with a past-due balance",
    "delinq_trend": "Worsening payment pattern over recent months",
    "months_since_delinq": "Insufficient time since most recent delinquency",
    "util_current": "Balance is high relative to the credit limit",
    "util_mean": "Sustained high balance-to-limit ratio",
    "util_max": "Peak balance-to-limit ratio too high",
    "util_trend": "Rising balance-to-limit ratio",
    "util_volatility": "Unstable balance history",
    "pay_ratio_mean": "Payments are small relative to amount billed",
    "pay_ratio_min": "One or more months with minimal payment",
    "zero_payment_months": "Months with no payment received",
    "full_payment_months": "Infrequent payment of statement balance in full",
    "payment_to_limit_mean": "Low payment volume relative to credit line",
    "bill_growth": "Rapidly increasing outstanding balance",
    "avg_bill": "High average outstanding balance",
    "limit_bal": "Credit limit relative to overall profile",
    "age": "Length of credit profile",
    "education": "Profile characteristics relative to reference population",
    "revolver_type": "Revolving-balance usage pattern",
}

"""Data loading, feature engineering, and leakage-safe splitting.

The raw file gives six monthly snapshots per account. Raw snapshots are poor
features (they encode absolute currency amounts and month position), so they
are compressed into behavioural ratios: delinquency severity, credit
utilization, and repayment adequacy — the three axes a credit analyst reasons
about.

PAY_n encoding (per the dataset authors):
   -2 = no consumption   -1 = paid in full   0 = revolving credit
    1..9 = months past due
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from creditlens import config

EDUCATION_MAP = {1: "Graduate school", 2: "University", 3: "High school"}
MARRIAGE_MAP = {1: "Married", 2: "Single", 3: "Other"}
SEX_MAP = {1: "Male", 2: "Female"}

EPS = 1.0  # currency floor, avoids divide-by-zero on zero bills (NT$)


def load_raw(path=None) -> pd.DataFrame:
    df = pd.read_excel(path or config.RAW_XLS, header=1)
    return df.rename(columns={"default payment next month": config.TARGET})


def _delinquency_features(df: pd.DataFrame, out: pd.DataFrame) -> None:
    pay = df[config.PAY_COLS].to_numpy()  # column 0 = most recent month
    past_due = np.clip(pay, 0, None)

    out["delinq_current"] = pay[:, 0]
    out["delinq_max"] = past_due.max(axis=1)
    out["delinq_months"] = (pay > 0).sum(axis=1)
    # Positive => payment behaviour deteriorating (recent worse than oldest).
    out["delinq_trend"] = pay[:, 0] - pay[:, 5]

    # Months since the most recent delinquency; 6 means "none in window".
    is_delinq = pay > 0
    out["months_since_delinq"] = np.where(is_delinq.any(axis=1), is_delinq.argmax(axis=1), 6)


def _utilization_features(df: pd.DataFrame, out: pd.DataFrame) -> None:
    limit = df["LIMIT_BAL"].to_numpy(dtype=float)
    bills = df[config.BILL_COLS].to_numpy(dtype=float)
    # Negative bills are credit balances (overpayment) — floor at zero.
    util = np.clip(bills, 0, None) / np.maximum(limit, EPS)[:, None]

    out["util_current"] = util[:, 0]
    out["util_mean"] = util.mean(axis=1)
    out["util_max"] = util.max(axis=1)
    out["util_trend"] = util[:, 0] - util[:, 5]
    out["util_volatility"] = util.std(axis=1)
    out["avg_bill"] = bills.mean(axis=1)
    # Growth of the outstanding balance across the window.
    growth = (bills[:, 0] - bills[:, 5]) / np.maximum(np.abs(bills[:, 5]), EPS)
    out["bill_growth"] = np.clip(growth, -10, 10)


def _repayment_features(df: pd.DataFrame, out: pd.DataFrame) -> None:
    limit = df["LIMIT_BAL"].to_numpy(dtype=float)
    bills = df[config.BILL_COLS].to_numpy(dtype=float)
    pays = df[config.PAY_AMT_COLS].to_numpy(dtype=float)

    # PAY_AMT{i} is the payment made against BILL_AMT{i+1} (the prior month's
    # statement). Only five aligned pairs exist in a six-month window.
    prior_bills = np.clip(bills[:, 1:], 0, None)
    aligned_pays = pays[:, :5]
    ratio = np.clip(aligned_pays / np.maximum(prior_bills, EPS), 0, 2)
    billed = prior_bills > EPS
    n_billed = np.maximum(billed.sum(axis=1), 1)
    any_billed = billed.any(axis=1)

    out["pay_ratio_mean"] = np.where(any_billed, (ratio * billed).sum(axis=1) / n_billed, 1.0)
    out["pay_ratio_min"] = np.where(any_billed, np.where(billed, ratio, np.inf).min(axis=1), 1.0)
    out["zero_payment_months"] = ((aligned_pays <= 0) & billed).sum(axis=1)
    out["full_payment_months"] = ((ratio >= 0.99) & billed).sum(axis=1)
    out["payment_to_limit_mean"] = pays.mean(axis=1) / np.maximum(limit, EPS)


def engineer(df: pd.DataFrame) -> pd.DataFrame:
    """Raw snapshots -> behavioural features + audit columns."""
    out = pd.DataFrame(index=df.index)

    out["limit_bal"] = df["LIMIT_BAL"].astype(float)
    out["age"] = df["AGE"].astype(int)

    _delinquency_features(df, out)
    _utilization_features(df, out)
    _repayment_features(df, out)

    # Undocumented education codes (0, 4, 5, 6) collapse to "Other".
    out["education"] = df["EDUCATION"].map(EDUCATION_MAP).fillna("Other")

    # Behavioural segment: how the account uses its revolving line.
    out["revolver_type"] = np.select(
        [
            out["full_payment_months"] >= 4,
            out["util_mean"] >= 0.75,
            out["util_mean"] <= 0.05,
        ],
        ["Transactor", "Heavy revolver", "Dormant"],
        default="Moderate revolver",
    )

    # Audit-only columns (never in config.FEATURES).
    out["sex"] = df["SEX"].map(SEX_MAP).fillna("Unknown")
    out["marriage"] = df["MARRIAGE"].map(MARRIAGE_MAP).fillna("Other")
    out["age_bucket"] = pd.cut(
        out["age"],
        [20, 30, 40, 50, 60, 100],
        labels=["21-30", "31-40", "41-50", "51-60", "60+"],
        right=True,
    ).astype(str)

    out[config.TARGET] = df[config.TARGET].astype(int)
    return out.reset_index(drop=True)


def split(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Stratified train/val/test split — one row per account, so no leakage."""
    train_val, test = train_test_split(
        df,
        test_size=config.TEST_SIZE,
        stratify=df[config.TARGET],
        random_state=config.RANDOM_STATE,
    )
    val_frac = config.VAL_SIZE / (1 - config.TEST_SIZE)
    train, val = train_test_split(
        train_val,
        test_size=val_frac,
        stratify=train_val[config.TARGET],
        random_state=config.RANDOM_STATE,
    )
    return train.reset_index(drop=True), val.reset_index(drop=True), test.reset_index(drop=True)


def load_clean_splits(path=None):
    return split(engineer(load_raw(path)))

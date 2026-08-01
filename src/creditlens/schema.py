"""Pandera schema — the contract every engineered frame must satisfy.

Catches feature-engineering regressions (ratios escaping their bounds, counts
going negative) before they reach the model.
"""

from __future__ import annotations

import pandera.pandas as pa
from pandera.pandas import Check, Column

from creditlens import config

CLEAN_SCHEMA = pa.DataFrameSchema(
    {
        config.TARGET: Column(int, Check.isin([0, 1])),
        "limit_bal": Column(float, Check.gt(0)),
        "age": Column(int, Check.in_range(18, 100)),
        "delinq_current": Column(int, Check.in_range(-2, 9)),
        "delinq_max": Column(int, Check.in_range(0, 9)),
        "delinq_months": Column(int, Check.in_range(0, 6)),
        "delinq_trend": Column(int, Check.in_range(-11, 11)),
        "months_since_delinq": Column(int, Check.in_range(0, 6)),
        "util_current": Column(float, Check.ge(0)),
        "util_mean": Column(float, Check.ge(0)),
        "util_max": Column(float, Check.ge(0)),
        "util_trend": Column(float),
        "util_volatility": Column(float, Check.ge(0)),
        "pay_ratio_mean": Column(float, Check.in_range(0, 2)),
        "pay_ratio_min": Column(float, Check.in_range(0, 2)),
        "zero_payment_months": Column(int, Check.in_range(0, 5)),
        "full_payment_months": Column(int, Check.in_range(0, 5)),
        "payment_to_limit_mean": Column(float, Check.ge(0)),
        "bill_growth": Column(float, Check.in_range(-10, 10)),
        "avg_bill": Column(float),
        "education": Column(
            str, Check.isin(["Graduate school", "University", "High school", "Other"])
        ),
        "revolver_type": Column(
            str, Check.isin(["Transactor", "Heavy revolver", "Dormant", "Moderate revolver"])
        ),
        # Audit-only columns.
        "sex": Column(str, Check.isin(["Male", "Female", "Unknown"])),
        "marriage": Column(str, Check.isin(["Married", "Single", "Other"])),
        "age_bucket": Column(str),
    },
    strict=False,
    coerce=True,
)


def validate(df):
    """Raise pandera.errors.SchemaError when the frame violates the contract."""
    return CLEAN_SCHEMA.validate(df)

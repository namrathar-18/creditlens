"""Feature-engineering contract tests — these catch silent data corruption."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from creditlens import config, schema
from creditlens.data import engineer, split


@pytest.fixture(scope="module")
def raw() -> pd.DataFrame:
    """A hand-built frame with known behaviour, so expectations are exact."""
    rows = []
    # 0: pristine transactor — pays in full, no delinquency, low utilization.
    rows.append(
        {
            "LIMIT_BAL": 200000,
            "SEX": 2,
            "EDUCATION": 1,
            "MARRIAGE": 2,
            "AGE": 35,
            **{c: -1 for c in config.PAY_COLS},
            **{c: 5000 for c in config.BILL_COLS},
            **{c: 5000 for c in config.PAY_AMT_COLS},
            "default_next_month": 0,
        }
    )
    # 1: deep delinquency, maxed out, minimal payments.
    rows.append(
        {
            "LIMIT_BAL": 20000,
            "SEX": 1,
            "EDUCATION": 3,
            "MARRIAGE": 1,
            "AGE": 52,
            "PAY_0": 4,
            "PAY_2": 3,
            "PAY_3": 2,
            "PAY_4": 2,
            "PAY_5": 1,
            "PAY_6": 0,
            **{c: 19500 for c in config.BILL_COLS},
            **{c: 0 for c in config.PAY_AMT_COLS},
            "default_next_month": 1,
        }
    )
    # 2: dormant — no consumption at all.
    rows.append(
        {
            "LIMIT_BAL": 100000,
            "SEX": 2,
            "EDUCATION": 9,
            "MARRIAGE": 0,
            "AGE": 24,
            **{c: -2 for c in config.PAY_COLS},
            **{c: 0 for c in config.BILL_COLS},
            **{c: 0 for c in config.PAY_AMT_COLS},
            "default_next_month": 0,
        }
    )
    return pd.DataFrame(rows)


def test_engineered_frame_satisfies_schema(raw):
    schema.validate(engineer(raw))


def test_transactor_profile(raw):
    row = engineer(raw).iloc[0]
    assert row["delinq_max"] == 0
    assert row["delinq_months"] == 0
    assert row["months_since_delinq"] == 6  # no delinquency in the window
    assert row["util_mean"] == pytest.approx(0.025, abs=1e-6)
    assert row["full_payment_months"] == 5
    assert row["revolver_type"] == "Transactor"


def test_delinquent_profile(raw):
    row = engineer(raw).iloc[1]
    assert row["delinq_current"] == 4
    assert row["delinq_max"] == 4
    assert row["delinq_months"] == 5  # PAY_6 == 0 is revolving, not past due
    assert row["months_since_delinq"] == 0  # delinquent right now
    assert row["delinq_trend"] == 4  # worsened from 0 to 4
    assert row["util_mean"] == pytest.approx(0.975, abs=1e-3)
    assert row["zero_payment_months"] == 5
    assert row["revolver_type"] == "Heavy revolver"


def test_dormant_account_does_not_divide_by_zero(raw):
    row = engineer(raw).iloc[2]
    assert np.isfinite(row["util_mean"]) and row["util_mean"] == 0
    assert np.isfinite(row["bill_growth"])
    # No bills issued => payment ratio defaults to "fully paid", not NaN.
    assert row["pay_ratio_mean"] == 1.0
    assert row["revolver_type"] == "Dormant"


def test_undocumented_categories_collapse_to_other(raw):
    out = engineer(raw)
    assert out.iloc[2]["education"] == "Other"  # EDUCATION == 9
    assert out.iloc[2]["marriage"] == "Other"  # MARRIAGE == 0


def test_protected_attributes_are_not_features():
    """The core fair-lending guarantee, enforced as a test."""
    for protected in ("sex", "marriage"):
        assert protected not in config.FEATURES
    assert "sex" in config.FAIRNESS_SLICES and "marriage" in config.FAIRNESS_SLICES


def test_splits_are_disjoint_and_stratified(raw):
    df = engineer(pd.concat([raw] * 400, ignore_index=True))
    df[config.TARGET] = np.resize([0, 1], len(df))
    df["account_id"] = np.arange(len(df))  # tag rows so we can prove disjointness

    train, val, test = split(df)
    assert len(train) + len(val) + len(test) == len(df)

    ids = [set(part["account_id"]) for part in (train, val, test)]
    assert set.union(*ids) == set(df["account_id"])
    for a, b in ((0, 1), (0, 2), (1, 2)):
        assert not ids[a] & ids[b], "an account leaked across splits"

    for part in (train, val, test):
        assert abs(part[config.TARGET].mean() - df[config.TARGET].mean()) < 0.05

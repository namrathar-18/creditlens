"""Drift detection must stay quiet on stable data and fire on real shifts."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from creditlens.drift import PSI_ALERT, build_reference, drift_report


@pytest.fixture(scope="module")
def reference():
    rng = np.random.default_rng(7)
    n = 5000
    frame = pd.DataFrame(
        {
            "util_mean": rng.beta(2, 5, n),
            "limit_bal": rng.lognormal(11.5, 0.6, n),
            "delinq_max": rng.poisson(0.4, n).clip(0, 9),
            "education": rng.choice(["University", "Graduate school", "High school"], n),
            "revolver_type": rng.choice(["Transactor", "Heavy revolver", "Moderate revolver"], n),
        }
    )
    # build_reference only reads the configured columns it knows about.
    return build_reference(frame.reindex(columns=_ref_columns(), fill_value=0.0)), frame


def _ref_columns():
    from creditlens import config

    return config.NUMERIC_COLS + config.CATEGORICAL_COLS


def test_same_distribution_reports_ok(reference):
    ref, frame = reference
    rng = np.random.default_rng(8)
    fresh = pd.DataFrame(
        {
            "util_mean": rng.beta(2, 5, 3000),
            "limit_bal": rng.lognormal(11.5, 0.6, 3000),
            "delinq_max": rng.poisson(0.4, 3000).clip(0, 9),
        }
    )
    report = drift_report(ref, fresh)
    assert report["overall_status"] == "ok"
    assert report["n_rows"] == 3000


def test_shifted_numeric_feature_alerts(reference):
    ref, _ = reference
    rng = np.random.default_rng(9)
    shifted = pd.DataFrame(
        {
            "util_mean": rng.beta(8, 2, 3000),  # utilization pushed far higher
        }
    )
    report = drift_report(ref, shifted)
    assert report["overall_status"] == "alert"
    worst = report["features"][0]
    assert worst["feature"] == "util_mean"
    assert worst["psi"] >= PSI_ALERT
    assert worst["ks_pvalue"] < 0.01


def test_categorical_shift_is_detected(reference):
    ref, _ = reference
    skewed = pd.DataFrame({"education": ["High school"] * 2000})
    report = drift_report(ref, skewed)
    education = next(f for f in report["features"] if f["feature"] == "education")
    assert education["type"] == "categorical"
    assert education["psi"] >= PSI_ALERT
    assert education["ks_pvalue"] is None


def test_psi_is_invariant_to_batch_size():
    """The same distribution shape must score the same PSI at any scale."""
    from creditlens.drift import _psi

    expected = np.array([1000.0, 1000.0, 1000.0, 1000.0])
    actual = np.array([1000.0, 1000.0, 1000.0, 0.0])  # one empty bin

    full = _psi(expected, actual)
    hundredth = _psi(expected / 100.0, actual / 100.0)

    assert full == pytest.approx(hundredth, rel=1e-9)


def test_psi_is_zero_for_identical_distributions():
    counts = np.array([500.0, 300.0, 200.0])
    assert _psi_of(counts, counts) == pytest.approx(0.0, abs=1e-12)


def _psi_of(a, b):
    from creditlens.drift import _psi

    return _psi(a, b)


def test_reference_builds_on_dataset_smaller_than_ks_sample():
    """A short training frame must not blow up the KS sample draw."""
    rng = np.random.default_rng(11)
    n = 500  # deliberately below KS_SAMPLE
    small = pd.DataFrame(
        {col: rng.normal(50, 10, n) for col in _ref_columns()},
    )
    for col in _ref_columns():
        from creditlens import config

        if col in config.CATEGORICAL_COLS:
            small[col] = rng.choice(["a", "b"], n)

    ref = build_reference(small)

    for col, entry in ref["numeric"].items():
        assert len(entry["values_sample"]) == n, col


def test_features_ranked_by_severity(reference):
    ref, _ = reference
    rng = np.random.default_rng(10)
    batch = pd.DataFrame(
        {
            "util_mean": rng.beta(8, 2, 2000),
            "limit_bal": rng.lognormal(11.5, 0.6, 2000),
        }
    )
    psis = [f["psi"] for f in drift_report(ref, batch)["features"]]
    assert psis == sorted(psis, reverse=True)

"""Calibration selection must be honest — it should refuse to help when it can't."""

from __future__ import annotations

import numpy as np

from creditlens.calibration import (
    CALIBRATORS,
    IdentityCalibrator,
    select_calibrator,
)


def _rng():
    return np.random.default_rng(0)


def test_identity_wins_on_already_calibrated_scores():
    """If scores are already true probabilities, adding a transform is wrong."""
    rng = _rng()
    p = rng.uniform(0.02, 0.95, 4000)
    y = rng.binomial(1, p)
    _, _, selection = select_calibrator(p, y)
    assert selection["selected"] == "identity"


def test_calibration_fixes_systematically_distorted_scores():
    """A squashed score should be repaired by a fitted calibrator."""
    rng = _rng()
    true_p = rng.uniform(0.02, 0.95, 4000)
    y = rng.binomial(1, true_p)
    distorted = true_p**2  # systematically under-confident

    fitted, oof, selection = select_calibrator(distorted, y)
    assert selection["selected"] != "identity"

    identity_brier = np.mean((distorted - y) ** 2)
    assert np.mean((oof - y) ** 2) < identity_brier


def test_selection_reports_every_candidate():
    rng = _rng()
    p = rng.uniform(0.05, 0.9, 1500)
    y = rng.binomial(1, p)
    _, _, selection = select_calibrator(p, y)
    assert {c["method"] for c in selection["candidates"]} == set(CALIBRATORS)
    briers = [c["oof_brier"] for c in selection["candidates"]]
    assert briers == sorted(briers)  # ranked best-first


def test_identity_calibrator_is_a_true_noop():
    p = np.array([0.1, 0.5, 0.9])
    assert np.array_equal(IdentityCalibrator().fit(p, [0, 1, 1]).predict(p), p)


def test_calibrated_probabilities_stay_in_unit_interval():
    rng = _rng()
    p = rng.uniform(0.01, 0.99, 2000)
    y = rng.binomial(1, p**1.5)
    for factory in CALIBRATORS.values():
        out = factory().fit(p, y).predict(np.array([0.0, 0.5, 1.0]))
        assert np.all((out >= 0) & (out <= 1))

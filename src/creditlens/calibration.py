"""Probability calibration with honest method selection.

A gradient-boosted model trained without class reweighting is often already
well calibrated, in which case forcing isotonic regression on a small
validation set makes things *worse*. So rather than assuming a method, this
module fits isotonic, Platt (sigmoid), and identity, scores each by
out-of-fold Brier on the validation set, and keeps the winner.

Selection uses K-fold out-of-fold predictions: fitting and scoring a
calibrator on the same rows would flatter the flexible method (isotonic) and
pick it every time.
"""

from __future__ import annotations

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss
from sklearn.model_selection import StratifiedKFold

from creditlens import config

EPS = 1e-6


class IdentityCalibrator:
    """No-op calibrator — the honest option when the model is already sharp."""

    method = "identity"

    def fit(self, p, y):  # noqa: ARG002
        return self

    def predict(self, p):
        return np.asarray(p, dtype=float)


class PlattCalibrator:
    """Logistic regression on the log-odds of the raw score (Platt scaling)."""

    method = "sigmoid"

    def __init__(self):
        self._lr = LogisticRegression(max_iter=1000)

    @staticmethod
    def _logit(p):
        p = np.clip(np.asarray(p, dtype=float), EPS, 1 - EPS)
        return np.log(p / (1 - p)).reshape(-1, 1)

    def fit(self, p, y):
        self._lr.fit(self._logit(p), y)
        return self

    def predict(self, p):
        return self._lr.predict_proba(self._logit(p))[:, 1]


class IsotonicCalibrator:
    """Non-parametric monotone mapping — flexible, but data-hungry."""

    method = "isotonic"

    def __init__(self):
        self._iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)

    def fit(self, p, y):
        self._iso.fit(np.asarray(p, dtype=float), y)
        return self

    def predict(self, p):
        return self._iso.predict(np.asarray(p, dtype=float))


CALIBRATORS = {
    "identity": IdentityCalibrator,
    "sigmoid": PlattCalibrator,
    "isotonic": IsotonicCalibrator,
}


def select_calibrator(raw_prob, y, n_splits: int = 5):
    """Pick the calibration method with the best out-of-fold Brier score.

    Returns (fitted_calibrator, oof_probabilities_of_winner, comparison_table).
    """
    raw_prob = np.asarray(raw_prob, dtype=float)
    y = np.asarray(y)
    folds = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=config.RANDOM_STATE)

    oof: dict[str, np.ndarray] = {name: np.zeros_like(raw_prob) for name in CALIBRATORS}
    for train_idx, test_idx in folds.split(raw_prob.reshape(-1, 1), y):
        for name, factory in CALIBRATORS.items():
            cal = factory().fit(raw_prob[train_idx], y[train_idx])
            oof[name][test_idx] = cal.predict(raw_prob[test_idx])

    comparison = [
        {"method": name, "oof_brier": float(brier_score_loss(y, probs))}
        for name, probs in oof.items()
    ]
    comparison.sort(key=lambda r: r["oof_brier"])
    winner = comparison[0]["method"]

    # Refit the winner on all validation rows now that the choice is locked in.
    fitted = CALIBRATORS[winner]().fit(raw_prob, y)
    return fitted, oof[winner], {"selected": winner, "candidates": comparison}

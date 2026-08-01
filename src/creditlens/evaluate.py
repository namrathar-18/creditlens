"""Model evaluation: discrimination, calibration, and cost-based thresholding."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from creditlens import config


def discrimination_metrics(y_true, y_prob) -> dict[str, float]:
    return {
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "pr_auc": float(average_precision_score(y_true, y_prob)),
        "brier": float(brier_score_loss(y_true, y_prob)),
        "prevalence": float(np.mean(y_true)),
    }


def calibration_curve_points(y_true, y_prob, n_bins: int = 10) -> list[dict[str, float]]:
    """Reliability-diagram points: mean predicted vs observed rate per bin."""
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)
    edges = np.quantile(y_prob, np.linspace(0, 1, n_bins + 1))
    edges[0], edges[-1] = 0.0, 1.0
    points = []
    for lo, hi in zip(edges[:-1], edges[1:], strict=True):
        mask = (y_prob >= lo) & (y_prob <= hi)
        if mask.sum() < 10:
            continue
        points.append(
            {
                "mean_predicted": float(y_prob[mask].mean()),
                "observed_rate": float(y_true[mask].mean()),
                "count": int(mask.sum()),
            }
        )
    return points


def expected_cost(y_true, y_prob, threshold: float) -> float:
    y_pred = (np.asarray(y_prob) >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    return float(config.COST_FN * fn + config.COST_FP * fp) / len(y_true)


def pick_threshold(y_true, y_prob) -> dict[str, float]:
    """Choose the operating threshold minimizing expected cost on validation."""
    grid = np.linspace(0.02, 0.6, 117)
    costs = [expected_cost(y_true, y_prob, t) for t in grid]
    best = grid[int(np.argmin(costs))]
    return {"threshold": float(best), "expected_cost": float(min(costs))}


def classification_report_at(y_true, y_prob, threshold: float) -> dict[str, float]:
    y_pred = (np.asarray(y_prob) >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    return {
        "threshold": float(threshold),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "tn": int(tn),
    }

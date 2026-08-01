"""Subgroup fairness audit: performance parity across protected slices."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from creditlens import config


def subgroup_report(
    df: pd.DataFrame, y_prob: np.ndarray, threshold: float, min_group: int = 100
) -> dict:
    """AUC, recall, and flag-rate per demographic slice.

    Groups smaller than `min_group` are withheld (unstable estimates and a
    re-identification risk).
    """
    y_true = df[config.TARGET].to_numpy()
    y_pred = (y_prob >= threshold).astype(int)
    report: dict[str, list[dict]] = {}
    for slice_col in config.FAIRNESS_SLICES:
        rows = []
        for value, idx in df.groupby(slice_col, observed=True).groups.items():
            idx = np.asarray(df.index.get_indexer(idx))
            if len(idx) < min_group or len(np.unique(y_true[idx])) < 2:
                continue
            rows.append(
                {
                    "group": str(value),
                    "n": int(len(idx)),
                    "auc": float(roc_auc_score(y_true[idx], y_prob[idx])),
                    "recall": float(
                        y_pred[idx][y_true[idx] == 1].mean() if (y_true[idx] == 1).any() else 0.0
                    ),
                    "flag_rate": float(y_pred[idx].mean()),
                    "prevalence": float(y_true[idx].mean()),
                }
            )
        rows.sort(key=lambda r: -r["n"])
        report[slice_col] = rows
    report["summary"] = _parity_summary(report)
    return report


def _parity_summary(report: dict) -> dict:
    """Largest within-slice gaps — the headline fairness numbers."""
    gaps = {}
    for slice_col, rows in report.items():
        if slice_col == "summary" or not isinstance(rows, list) or len(rows) < 2:
            continue
        aucs = [r["auc"] for r in rows]
        recalls = [r["recall"] for r in rows]
        gaps[slice_col] = {
            "auc_gap": round(max(aucs) - min(aucs), 4),
            "recall_gap": round(max(recalls) - min(recalls), 4),
        }
    return gaps

"""Data-drift monitoring: PSI for all features, KS test for numerics."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from creditlens import config

PSI_BINS = 10
PSI_ALERT = 0.2  # industry rule of thumb: >0.2 = significant shift
PSI_WARN = 0.1
KS_SAMPLE = 2000  # rows kept per feature for the KS test; capped at len(df)


def _proportions(counts: np.ndarray, eps: float) -> np.ndarray:
    """Normalise counts to proportions, then floor them.

    The floor has to land on the proportion, not the count: flooring a count
    leaves the bin's share at eps/total, which shrinks as the batch grows and
    makes the PSI of an identical distribution depend on sample size.
    """
    counts = np.asarray(counts, dtype=float)
    total = counts.sum()
    if total <= 0:
        return np.full(counts.shape, 1.0 / len(counts))
    return np.clip(counts / total, eps, None)


def _psi(expected: np.ndarray, actual: np.ndarray, eps: float = 1e-4) -> float:
    e = _proportions(expected, eps)
    a = _proportions(actual, eps)
    return float(np.sum((a - e) * np.log(a / e)))


def build_reference(df: pd.DataFrame) -> dict:
    """Snapshot of training-time distributions, stored with the model."""
    ref: dict[str, dict] = {"numeric": {}, "categorical": {}}
    for col in config.NUMERIC_COLS:
        edges = np.unique(np.quantile(df[col], np.linspace(0, 1, PSI_BINS + 1)))
        counts, _ = np.histogram(df[col], bins=edges)
        ref["numeric"][col] = {
            "edges": [float(x) for x in edges],
            "counts": [int(c) for c in counts],
            "values_sample": [
                float(x) for x in df[col].sample(min(len(df), KS_SAMPLE), random_state=0)
            ],
        }
    for col in config.CATEGORICAL_COLS:
        vc = df[col].value_counts()
        ref["categorical"][col] = {str(k): int(v) for k, v in vc.items()}
    return ref


def drift_report(reference: dict, current: pd.DataFrame) -> dict:
    """Compare a live batch against the training reference."""
    features = []
    for col, ref in reference["numeric"].items():
        if col not in current:
            continue
        edges = np.asarray(ref["edges"])
        cur_counts, _ = np.histogram(current[col], bins=edges)
        psi = _psi(np.asarray(ref["counts"], dtype=float), cur_counts.astype(float))
        ks = ks_2samp(ref["values_sample"], current[col])
        features.append(
            {
                "feature": col,
                "type": "numeric",
                "psi": round(psi, 4),
                "ks_pvalue": float(ks.pvalue),
                "status": _status(psi),
            }
        )
    for col, ref_counts in reference["categorical"].items():
        if col not in current:
            continue
        cats = list(ref_counts.keys())
        cur_vc = current[col].astype(str).value_counts()
        expected = np.asarray([ref_counts[c] for c in cats], dtype=float)
        actual = np.asarray([cur_vc.get(c, 0) for c in cats], dtype=float)
        psi = _psi(expected, actual)
        features.append(
            {
                "feature": col,
                "type": "categorical",
                "psi": round(psi, 4),
                "ks_pvalue": None,
                "status": _status(psi),
            }
        )
    features.sort(key=lambda f: -f["psi"])
    worst = features[0]["psi"] if features else 0.0
    return {
        "n_rows": int(len(current)),
        "overall_status": _status(worst),
        "features": features,
    }


def _status(psi: float) -> str:
    if psi >= PSI_ALERT:
        return "alert"
    if psi >= PSI_WARN:
        return "warn"
    return "ok"

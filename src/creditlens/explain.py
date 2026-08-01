"""SHAP explanations via XGBoost's native TreeSHAP (`pred_contribs`).

XGBoost implements Lundberg's exact TreeSHAP algorithm in its core library, so
per-feature contributions here are true SHAP values — no separate `shap`
package needed at runtime.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import xgboost as xgb

from creditlens import config
from creditlens.features import feature_names, rollup_contributions


def _booster_and_matrix(pipeline, X: pd.DataFrame):
    pre = pipeline.named_steps["pre"]
    model = pipeline.named_steps["model"]
    Xt = pre.transform(X)
    dmat = xgb.DMatrix(Xt, feature_names=feature_names(pre))
    return model.get_booster(), dmat, feature_names(pre)


def shap_values(pipeline, X: pd.DataFrame) -> tuple[np.ndarray, float, list[str]]:
    """Per-row SHAP contributions (log-odds space) and the base value."""
    booster, dmat, names = _booster_and_matrix(pipeline, X)
    contribs = booster.predict(dmat, pred_contribs=True)
    return contribs[:, :-1], float(contribs[0, -1]), names


def explain_row(pipeline, row: pd.DataFrame, top_k: int = 8) -> dict:
    """Human-readable local explanation for one applicant."""
    contribs, base, names = shap_values(pipeline, row)
    rolled = rollup_contributions(names, contribs[0])
    top = list(rolled.items())[:top_k]
    return {
        "base_value_logodds": base,
        "top_factors": [
            {
                "feature": f,
                "contribution": round(c, 4),
                "direction": "raises risk" if c > 0 else "lowers risk",
                "value": _display_value(row, f),
            }
            for f, c in top
        ],
    }


def adverse_action_reasons(pipeline, row: pd.DataFrame, top_k: int = 4) -> list[dict]:
    """Principal reasons for denial, ranked by SHAP contribution.

    ECOA / Regulation B (12 CFR 1002.9) requires a creditor to disclose the
    specific principal reasons for adverse action. Only risk-INCREASING factors
    qualify, so negative contributions are filtered out.
    """
    contribs, _, names = shap_values(pipeline, row)
    rolled = rollup_contributions(names, contribs[0])
    reasons = []
    for feature, contribution in rolled.items():
        if contribution <= 0:
            continue
        reasons.append(
            {
                "feature": feature,
                "statement": config.REASON_CODES.get(feature, feature),
                "contribution": round(float(contribution), 4),
                "value": _display_value(row, feature),
            }
        )
        if len(reasons) == top_k:
            break
    return reasons


def global_importance(pipeline, X: pd.DataFrame, sample: int = 2000) -> dict[str, float]:
    """Mean |SHAP| per source feature over a sample — global importance."""
    Xs = X.sample(min(sample, len(X)), random_state=0)
    contribs, _, names = shap_values(pipeline, Xs)
    mean_abs = np.abs(contribs).mean(axis=0)
    return rollup_contributions(names, mean_abs)


def _display_value(row: pd.DataFrame, feature: str):
    if feature in row.columns:
        v = row.iloc[0][feature]
        return v.item() if hasattr(v, "item") else v
    return None

"""Feature pipeline: a single sklearn ColumnTransformer shared by every model."""

from __future__ import annotations

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from creditlens import config


def build_preprocessor(scale_numeric: bool = False) -> ColumnTransformer:
    """One-hot categoricals + passthrough/scaled numerics.

    Tree models get raw numerics (scale_numeric=False); the linear baseline
    gets standardized ones.
    """
    numeric: Pipeline | str
    if scale_numeric:
        numeric = Pipeline([("scale", StandardScaler())])
    else:
        numeric = "passthrough"
    return ColumnTransformer(
        [
            ("num", numeric, config.NUMERIC_COLS),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False, min_frequency=20),
                config.CATEGORICAL_COLS,
            ),
        ],
        verbose_feature_names_out=False,
    )


def feature_names(preprocessor: ColumnTransformer) -> list[str]:
    return list(preprocessor.get_feature_names_out())


def source_feature(name: str) -> str:
    """Map a transformed column back to its source column (for SHAP rollups)."""
    for cat in config.CATEGORICAL_COLS:
        if name.startswith(f"{cat}_"):
            return cat
    return name


def rollup_contributions(names: list[str], contribs: np.ndarray) -> dict[str, float]:
    """Sum one-hot SHAP contributions back to their source feature."""
    out: dict[str, float] = {}
    for n, c in zip(names, contribs, strict=True):
        out[source_feature(n)] = out.get(source_feature(n), 0.0) + float(c)
    return dict(sorted(out.items(), key=lambda kv: abs(kv[1]), reverse=True))

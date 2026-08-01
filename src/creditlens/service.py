"""Model service layer — artifact loading and the scoring path.

Kept separate from the FastAPI routes so the same logic is reachable from the
Streamlit UI, tests, and batch jobs without an HTTP hop.
"""

from __future__ import annotations

import json
from functools import lru_cache

import joblib
import pandas as pd

from creditlens import config
from creditlens.drift import drift_report
from creditlens.explain import adverse_action_reasons, explain_row


class ModelNotTrained(RuntimeError):
    """Raised when artifacts are missing — surfaced as HTTP 503."""


@lru_cache(maxsize=1)
def load_bundle() -> dict:
    """Load model + calibrator + metadata once per process."""
    if not config.MODEL_PATH.exists():
        raise ModelNotTrained(
            "artifacts/model.joblib not found — run `python -m creditlens.train` first"
        )
    metrics = json.loads(config.METRICS_PATH.read_text())
    return {
        "model": joblib.load(config.MODEL_PATH),
        "calibrator": joblib.load(config.CALIBRATOR_PATH),
        "metrics": metrics,
        "threshold": metrics["operating_point"]["threshold"],
        "fairness": json.loads(config.FAIRNESS_PATH.read_text()),
        "drift_reference": json.loads(config.DRIFT_REF_PATH.read_text()),
    }


def _frame(applicant: dict) -> pd.DataFrame:
    return pd.DataFrame([{k: applicant[k] for k in config.FEATURES}])


def probability(applicant: dict) -> float:
    bundle = load_bundle()
    raw = bundle["model"].predict_proba(_frame(applicant))[:, 1]
    return float(bundle["calibrator"].predict(raw)[0])


def score(applicant: dict, explain: bool = True) -> dict:
    """Score one applicant and, optionally, explain the decision."""
    bundle = load_bundle()
    row = _frame(applicant)
    raw = bundle["model"].predict_proba(row)[:, 1]
    prob = float(bundle["calibrator"].predict(raw)[0])
    threshold = bundle["threshold"]
    decision = "decline" if prob >= threshold else "approve"

    result = {
        "probability_of_default": round(prob, 4),
        "decision": decision,
        "threshold": round(threshold, 4),
        "risk_band": risk_band(prob),
    }
    if explain:
        result["explanation"] = explain_row(bundle["model"], row)
        if decision == "decline":
            result["adverse_action_reasons"] = adverse_action_reasons(bundle["model"], row)
    return result


def score_batch(applicants: list[dict]) -> list[dict]:
    """Vectorised scoring — one model call for the whole batch."""
    bundle = load_bundle()
    frame = pd.DataFrame([{k: a[k] for k in config.FEATURES} for a in applicants])
    raw = bundle["model"].predict_proba(frame)[:, 1]
    probs = bundle["calibrator"].predict(raw)
    threshold = bundle["threshold"]
    return [
        {
            "probability_of_default": round(float(p), 4),
            "decision": "decline" if p >= threshold else "approve",
            "risk_band": risk_band(float(p)),
        }
        for p in probs
    ]


def risk_band(prob: float) -> str:
    if prob < 0.10:
        return "Low"
    if prob < 0.25:
        return "Moderate"
    if prob < 0.50:
        return "Elevated"
    return "High"


def check_drift(batch: list[dict]) -> dict:
    bundle = load_bundle()
    frame = pd.DataFrame(batch)
    return drift_report(bundle["drift_reference"], frame)


def sample_applicants() -> list[dict]:
    if not config.SAMPLE_APPLICANTS_PATH.exists():
        return []
    return json.loads(config.SAMPLE_APPLICANTS_PATH.read_text())

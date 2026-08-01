"""FastAPI scoring service.

Endpoints
    GET  /health              liveness + which artifacts are loaded
    GET  /model/card          metrics, fairness audit, operating point
    POST /score               single applicant + SHAP explanation
    POST /score/batch         vectorised scoring
    POST /adverse-action      ECOA notice (reason codes + narrative)
    POST /monitoring/drift    PSI/KS report for a live batch
    GET  /samples             real held-out rows for the demo UI
"""

from __future__ import annotations

import logging
import time
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from creditlens import __version__, config, narrative, service

log = logging.getLogger("creditlens.api")

app = FastAPI(
    title="CreditLens API",
    version=__version__,
    description="Explainable credit-default risk scoring with ECOA-compliant adverse action.",
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


class Applicant(BaseModel):
    """One account's engineered behavioural profile.

    Protected attributes (sex, marital status) are intentionally absent: the
    model never receives them.
    """

    limit_bal: float = Field(..., gt=0, description="Credit limit (NT$)")
    age: int = Field(..., ge=18, le=100)
    delinq_current: int = Field(..., ge=-2, le=9, description="Most recent PAY status")
    delinq_max: int = Field(..., ge=0, le=9)
    delinq_months: int = Field(..., ge=0, le=6)
    delinq_trend: int = Field(..., ge=-11, le=11)
    months_since_delinq: int = Field(..., ge=0, le=6)
    util_current: float = Field(..., ge=0)
    util_mean: float = Field(..., ge=0)
    util_max: float = Field(..., ge=0)
    util_trend: float
    util_volatility: float = Field(..., ge=0)
    pay_ratio_mean: float = Field(..., ge=0, le=2)
    pay_ratio_min: float = Field(..., ge=0, le=2)
    zero_payment_months: int = Field(..., ge=0, le=5)
    full_payment_months: int = Field(..., ge=0, le=5)
    payment_to_limit_mean: float = Field(..., ge=0)
    bill_growth: float = Field(..., ge=-10, le=10)
    avg_bill: float
    education: Literal["Graduate school", "University", "High school", "Other"]
    revolver_type: Literal["Transactor", "Heavy revolver", "Dormant", "Moderate revolver"]


class BatchRequest(BaseModel):
    applicants: list[Applicant] = Field(..., min_length=1, max_length=1000)


class ScoreResponse(BaseModel):
    probability_of_default: float
    decision: str
    threshold: float
    risk_band: str
    explanation: dict | None = None
    adverse_action_reasons: list[dict] | None = None
    latency_ms: float


@app.get("/health")
def health() -> dict:
    try:
        bundle = service.load_bundle()
        return {
            "status": "ok",
            "version": __version__,
            "model_loaded": True,
            "calibration": bundle["metrics"]["calibration_selection"]["selected"],
            "threshold": round(bundle["threshold"], 4),
            "test_roc_auc": round(bundle["metrics"]["xgboost_calibrated"]["roc_auc"], 4),
        }
    except service.ModelNotTrained as exc:
        return {
            "status": "degraded",
            "version": __version__,
            "model_loaded": False,
            "detail": str(exc),
        }


@app.get("/model/card")
def model_card() -> dict:
    """Everything a model-risk reviewer needs: metrics, fairness, features."""
    try:
        bundle = service.load_bundle()
    except service.ModelNotTrained as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    metrics = bundle["metrics"]
    return {
        "model": "XGBoost (hist) + selected probability calibration",
        "task": "Binary classification — default in next billing cycle",
        "dataset": "UCI Default of Credit Card Clients (30,000 accounts, Taiwan 2005)",
        "metrics": {
            "baseline_logreg": metrics["baseline_logreg"],
            "xgboost": metrics["xgboost_calibrated"],
        },
        "calibration_selection": metrics["calibration_selection"],
        "operating_point": metrics["operating_point"],
        "calibration_curve": metrics["calibration"],
        "global_importance": metrics["global_importance"],
        "fairness": bundle["fairness"],
        "features_used": config.FEATURES,
        "protected_attributes_excluded": ["sex", "marriage"],
        "compliance_note": (
            "Sex and marital status are excluded from the feature set per ECOA / "
            "Regulation B (12 CFR 1002.6) and retained only for disparate-impact auditing."
        ),
    }


@app.post("/score", response_model=ScoreResponse)
def score(applicant: Applicant, explain: bool = True) -> dict:
    started = time.perf_counter()
    try:
        result = service.score(applicant.model_dump(), explain=explain)
    except service.ModelNotTrained as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    result["latency_ms"] = round((time.perf_counter() - started) * 1000, 2)
    return result


@app.post("/score/batch")
def score_batch(request: BatchRequest) -> dict:
    started = time.perf_counter()
    try:
        results = service.score_batch([a.model_dump() for a in request.applicants])
    except service.ModelNotTrained as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    elapsed = (time.perf_counter() - started) * 1000
    return {
        "count": len(results),
        "decline_rate": round(sum(r["decision"] == "decline" for r in results) / len(results), 4),
        "latency_ms": round(elapsed, 2),
        "throughput_per_s": round(len(results) / max(elapsed / 1000, 1e-6), 1),
        "results": results,
    }


@app.post("/adverse-action")
def adverse_action(applicant: Applicant) -> dict:
    """Full ECOA notice: decision, SHAP-derived reasons, plain-English text."""
    try:
        result = service.score(applicant.model_dump(), explain=True)
    except service.ModelNotTrained as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    reasons = result.get("adverse_action_reasons", [])
    note = narrative.generate(result["decision"], reasons, result["probability_of_default"])
    return {
        "decision": result["decision"],
        "probability_of_default": result["probability_of_default"],
        "principal_reasons": reasons,
        "notice": note["text"],
        "notice_source": note["source"],
    }


@app.post("/monitoring/drift")
def drift(request: BatchRequest) -> dict:
    try:
        return service.check_drift([a.model_dump() for a in request.applicants])
    except service.ModelNotTrained as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.get("/samples")
def samples() -> dict:
    return {"applicants": service.sample_applicants()}

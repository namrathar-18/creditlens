"""API contract tests. Skipped automatically when the model has not been trained."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from creditlens import config, service
from creditlens.api import app

pytestmark = pytest.mark.skipif(
    not config.MODEL_PATH.exists(), reason="run `python -m creditlens.train` first"
)


@pytest.fixture(scope="module")
def client():
    return TestClient(app)


@pytest.fixture(scope="module")
def applicant():
    samples = service.sample_applicants()
    assert samples, "no sample applicants were written during training"
    return {k: v for k, v in samples[0].items() if k != "_risk"}


@pytest.fixture(scope="module")
def riskiest():
    samples = service.sample_applicants()
    worst = max(samples, key=lambda s: s["_risk"])
    return {k: v for k, v in worst.items() if k != "_risk"}


def test_health_reports_a_loaded_model(client):
    body = client.get("/health").json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True
    assert 0 < body["threshold"] < 1


def test_score_returns_a_calibrated_probability(client, applicant):
    body = client.post("/score", json=applicant).json()
    assert 0.0 <= body["probability_of_default"] <= 1.0
    assert body["decision"] in {"approve", "decline"}
    assert body["risk_band"] in {"Low", "Moderate", "Elevated", "High"}
    assert body["latency_ms"] > 0


def test_decision_agrees_with_threshold(client, applicant):
    body = client.post("/score", json=applicant).json()
    expected = "decline" if body["probability_of_default"] >= body["threshold"] else "approve"
    assert body["decision"] == expected


def test_shap_contributions_are_returned_and_ranked(client, applicant):
    factors = client.post("/score", json=applicant).json()["explanation"]["top_factors"]
    assert factors
    magnitudes = [abs(f["contribution"]) for f in factors]
    assert magnitudes == sorted(magnitudes, reverse=True)
    assert all(f["direction"] in {"raises risk", "lowers risk"} for f in factors)


def test_adverse_action_only_cites_risk_increasing_factors(client, riskiest):
    body = client.post("/adverse-action", json=riskiest).json()
    if body["decision"] != "decline":
        pytest.skip("sampled applicant was approved")
    assert body["principal_reasons"], "a decline must state its principal reasons"
    assert len(body["principal_reasons"]) <= 4  # Reg B: principal reasons only
    assert all(r["contribution"] > 0 for r in body["principal_reasons"])
    assert body["notice"].strip()


def test_notice_never_mentions_a_protected_attribute(client, riskiest):
    body = client.post("/adverse-action", json=riskiest).json()
    lowered = body["notice"].lower()
    for banned in ("sex", "gender", "male", "female", "married", "marital", "race"):
        assert banned not in lowered


def test_rejects_out_of_range_input(client, applicant):
    bad = {**applicant, "util_current": -1.0}
    assert client.post("/score", json=bad).status_code == 422


def test_rejects_unknown_category(client, applicant):
    bad = {**applicant, "revolver_type": "Wildcard"}
    assert client.post("/score", json=bad).status_code == 422


def test_batch_matches_single_scoring(client, applicant):
    single = client.post("/score", json=applicant).json()
    batch = client.post("/score/batch", json={"applicants": [applicant]}).json()
    assert batch["count"] == 1
    assert batch["results"][0]["probability_of_default"] == pytest.approx(
        single["probability_of_default"], abs=1e-6
    )


def test_model_card_documents_the_ecoa_exclusion(client):
    card = client.get("/model/card").json()
    assert set(card["protected_attributes_excluded"]) == {"sex", "marriage"}
    for protected in ("sex", "marriage"):
        assert protected not in card["features_used"]
    assert card["fairness"]["summary"]


def test_drift_endpoint_scores_a_batch(client, applicant):
    body = client.post("/monitoring/drift", json={"applicants": [applicant] * 30}).json()
    assert body["overall_status"] in {"ok", "warn", "alert"}
    assert body["features"]

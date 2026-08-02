# CreditLens

**Explainable credit-default risk scoring — with the compliance layer a real lender would need.**

A production-shaped ML service that scores a credit account's probability of default in the next
billing cycle, explains every decision with exact SHAP attributions, turns those attributions into
ECOA-compliant adverse-action reasons, audits itself for disparate impact, and watches its own input
distribution for drift.

Built end-to-end in Python: data contract → feature engineering → tuned model → calibration →
threshold policy → FastAPI service → Streamlit console → Docker → CI.

---
## Live Demo: https://creditlens.onrender.com/

## Results

Trained on the UCI *Default of Credit Card Clients* dataset — 30,000 real accounts, 22.1% default
rate — split 21,000 / 4,500 / 4,500 (train / validation / test).

| Model | ROC-AUC | PR-AUC | Brier |
|---|---|---|---|
| Logistic regression (baseline) | 0.750 | 0.503 | 0.1417 |
| **XGBoost (shipped)** | **0.788** | **0.578** | **0.1321** |

At the shipped operating threshold of **0.205**: **precision 45.7%, recall 65.3%, F1 0.538**.
Scoring latency is **17 ms** single-request and **~1,700 accounts/sec** batched.

The threshold is not 0.5. It is chosen by minimising expected cost on validation, with a false
negative (approving an account that defaults) weighted 4× a false positive — which is the real
economics of a lending book, and it moves recall from 36% to 65%.

---

## Three decisions worth explaining

### 1. Protected attributes are excluded from the model, not just monitored

The raw dataset ships `SEX` and `MARRIAGE`. ECOA / Regulation B (12 CFR 1002.6) prohibits basing a
credit decision on either, so both are **removed from the feature set entirely** and retained only
as audit slices. The guarantee is pinned by a test, not a comment:

```python
def test_protected_attributes_are_not_features():
    for protected in ("sex", "marriage"):
        assert protected not in config.FEATURES
```

The audit confirms it worked — the recall gap across sex is **0.0004**:

| Slice | AUC gap | Recall gap |
|---|---|---|
| sex | 0.0087 | **0.0004** |
| marriage | 0.0198 | 0.0267 |
| education | 0.0547 | 0.0811 |
| age bucket | 0.0365 | 0.1031 |

Age shows the widest gap. It is disclosed rather than hidden: age is legally permissible in an
empirically derived scoring system, and burying the number would defeat the point of auditing.

### 2. Calibration is selected, not assumed

A default probability gets consumed as a *probability* — for expected-loss pricing and
provisioning — so it has to mean what it says. The usual move is to bolt isotonic regression on and
call it calibrated. Here isotonic, Platt scaling, and identity are compared by **out-of-fold Brier**
on validation:

| Method | Out-of-fold Brier |
|---|---|
| **identity (selected)** | **0.13103** |
| sigmoid (Platt) | 0.13114 |
| isotonic | 0.13184 |

Identity won. Because the model is trained without class reweighting, it is already well calibrated,
and forcing a transform on 4,500 validation rows made it measurably *worse*. The pipeline ships no
calibration — and the comparison table is served from `/model/card` so the choice is auditable.

Predicted vs observed on the test set bears it out: 0.045 → 0.047, 0.066 → 0.060, 0.086 → 0.089.

### 3. The LLM is never allowed to invent a reason

Reason codes are derived deterministically from SHAP contributions and mapped through a fixed
`REASON_CODES` table. The language model receives that finished list and is only permitted to
rewrite it as prose. It cannot add a reason, and if no API key is configured the service falls back
to a template — a lending decision never depends on an LLM being reachable.

```
POST /adverse-action
{
  "decision": "decline",
  "probability_of_default": 0.6432,
  "principal_reasons": [
    {"statement": "Recent payment(s) past due on this account",     "contribution": 0.83},
    {"statement": "Insufficient time since most recent delinquency", "contribution": 0.51},
    {"statement": "Severity of past delinquency on this account",    "contribution": 0.34},
    {"statement": "Payments are small relative to amount billed",    "contribution": 0.22}
  ],
  "notice": "We are unable to approve this application at this time...",
  "notice_source": "template"
}
```

---

## Feature engineering

Six monthly snapshots per account are poor features — they encode absolute currency amounts and
month position. They are compressed into the three axes a credit analyst actually reasons about:

- **Delinquency** — current and worst status, months delinquent, trend, recency
- **Utilization** — current / mean / max balance-to-limit, trend, volatility
- **Repayment adequacy** — payment-to-bill ratios, zero-payment months, full-payment months

Plus a behavioural segment (`Transactor` / `Heavy revolver` / `Moderate revolver` / `Dormant`).

By mean |SHAP|, the top drivers are `months_since_delinq` (0.331), `avg_bill` (0.239),
`delinq_current` (0.235), `delinq_max` (0.205), and `limit_bal` (0.144) — delinquency recency
dominates, which is what a credit risk officer would expect.

---

## Architecture

```
data.py ──► features.py ──► train.py ──► artifacts/
  │            │              │            model.joblib · calibrator.joblib
  │            │              │            metrics.json · fairness.json
schema.py   (ColumnTransformer)         drift_reference.json
(pandera contract)      │
                        ├── calibration.py   OOF method selection
                        ├── evaluate.py      discrimination · reliability · cost threshold
                        ├── explain.py       TreeSHAP · adverse-action reasons
                        ├── fairness.py      subgroup parity audit
                        └── drift.py         PSI + KS

service.py ──► api.py (FastAPI) ◄──HTTP── app/ui.py (Streamlit console)
                                  ▲
                             narrative.py (Gemini + deterministic fallback)
```

SHAP values come from **XGBoost's native `pred_contribs`**, which is Lundberg's exact TreeSHAP
implemented in the booster's C++ core. That keeps attributions exact while dropping the `shap`
package (and its `numba`/`llvmlite` chain) from the runtime image entirely.

### Endpoints

| Endpoint | Purpose |
|---|---|
| `GET /health` | Liveness, loaded artifacts, selected calibration |
| `GET /model/card` | Metrics, fairness audit, reliability curve, feature list |
| `POST /score` | Single applicant + SHAP explanation |
| `POST /score/batch` | Vectorised scoring, up to 1,000 accounts |
| `POST /adverse-action` | ECOA notice — reasons + plain-English text |
| `POST /monitoring/drift` | PSI / KS report against the training reference |
| `GET /samples` | Real held-out accounts for the console |

---

## Running it

```bash
pip install -r requirements-dev.txt && pip install -e .
```

Download `default of credit card clients.xls` from the
[UCI repository](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients)
into `data/raw/`, then:

```bash
python -m creditlens.train
```

That runs 30 Optuna trials against validation PR-AUC, selects the calibration method, picks the
cost-optimal threshold, and writes every artifact. Then:

```bash
uvicorn creditlens.api:app --port 8000
streamlit run app/ui.py
```

Or the whole thing in one container:

```bash
docker build -t creditlens . && docker run -p 7860:7860 creditlens
```

Set `GEMINI_API_KEY` to enable LLM-written notices; without it the deterministic template is used.

---

## Testing

27 tests covering the feature-engineering contract (exact expected values for hand-built
transactor / delinquent / dormant accounts), split disjointness, calibration selection behaviour,
drift sensitivity, and the API contract — including that an adverse-action notice never mentions a
protected attribute and that declines only ever cite risk-*increasing* factors.

```bash
pytest -q && ruff check src tests app
```

CI additionally builds the Docker image, boots it, and asserts the shipped model still loads and
has not regressed below 0.75 ROC-AUC.

---

## Stack

Python · scikit-learn · XGBoost · Optuna · MLflow · pandera · SHAP (TreeSHAP) · SciPy · FastAPI ·
Pydantic v2 · Streamlit · Plotly · Docker · GitHub Actions

## Data

[UCI Default of Credit Card Clients](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients)
(Yeh & Lien, 2009) — 30,000 Taiwanese credit-card accounts, April–September 2005. Public research
data; no personal information is processed. Currency amounts are New Taiwan dollars.

This is a portfolio project, not a deployed lending system. The regulatory framing is modelled
faithfully but is not legal advice.

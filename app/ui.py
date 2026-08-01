"""CreditLens — credit risk console (Streamlit).

Talks to the FastAPI service over HTTP so the deployed UI exercises the same
contract an external consumer would.

Single-process hosts (Streamlit Community Cloud) cannot run a second service, so
if the API is not already answering, it is started in a background thread inside
this process. The UI still speaks HTTP either way — the transport is identical,
only the process layout differs.
"""

from __future__ import annotations

import json
import os
import sys
import threading
import time
from pathlib import Path

import httpx
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

# Importable without `pip install -e .` (Streamlit Cloud runs the file directly).
SRC = Path(__file__).resolve().parents[1] / "src"
if SRC.is_dir() and str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

EXTERNAL_API = os.getenv("CREDITLENS_API", "http://127.0.0.1:8000")
TIMEOUT = 30.0

st.set_page_config(page_title="CreditLens", page_icon="◈", layout="wide")

ACCENT = "#2563eb"
DANGER = "#dc2626"
GOOD = "#059669"
MUTED = "#64748b"

st.markdown(
    """<style>
    .block-container {padding-top: 2.2rem; max-width: 1280px;}
    div[data-testid="stMetricValue"] {font-size: 1.6rem;}
    .cl-note {background:rgba(37,99,235,.07);border-left:3px solid #2563eb;
              padding:.75rem 1rem;border-radius:0 6px 6px 0;font-size:.9rem;}
    </style>""",
    unsafe_allow_html=True,
)


@st.cache_data(ttl=300, show_spinner=False)
def get(path: str):
    return httpx.get(f"{API}{path}", timeout=TIMEOUT).json()


def post(path: str, payload: dict):
    return httpx.post(f"{API}{path}", json=payload, timeout=TIMEOUT).json()


def _api_ready(base: str, timeout: float = 2.0) -> bool:
    try:
        return bool(httpx.get(f"{base}/health", timeout=timeout).json().get("model_loaded"))
    except Exception:  # noqa: BLE001
        return False


@st.cache_resource(show_spinner="Starting the scoring service…")
def resolve_api() -> str | None:
    """Use an already-running API, otherwise start one in this process.

    The embedded server takes an OS-assigned free port rather than a fixed one,
    so an unrelated service occupying 8000 cannot break the console. The socket
    is bound before the thread starts, which also removes the race between
    picking a port and listening on it.
    """
    if _api_ready(EXTERNAL_API):
        return EXTERNAL_API

    import socket

    import uvicorn

    from creditlens.api import app as api_app

    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]

    server = uvicorn.Server(uvicorn.Config(api_app, log_level="warning"))
    threading.Thread(target=lambda: server.run(sockets=[sock]), daemon=True).start()

    base = f"http://127.0.0.1:{port}"
    for _ in range(60):
        if _api_ready(base, timeout=1.5):
            return base
        time.sleep(0.5)
    return None


API = resolve_api()
if API is None:
    st.error(
        "The scoring service did not start. If you are running locally, launch it with "
        "`uvicorn creditlens.api:app --port 8000`, or set CREDITLENS_API to point at it."
    )
    st.stop()

health = get("/health")
if not health.get("model_loaded"):
    st.error("Model artifacts missing. Run `python -m creditlens.train` first.")
    st.stop()

card = get("/model/card")
samples = get("/samples")["applicants"]

st.title("CreditLens")
st.caption(
    "Explainable credit-default risk scoring — SHAP-derived adverse-action reasons, "
    "fair-lending audit, and drift monitoring."
)

c1, c2, c3, c4 = st.columns(4)
c1.metric(
    "Test ROC-AUC",
    f"{card['metrics']['xgboost']['roc_auc']:.3f}",
    f"{card['metrics']['xgboost']['roc_auc'] - card['metrics']['baseline_logreg']['roc_auc']:+.3f} vs baseline",
)
c2.metric(
    "PR-AUC",
    f"{card['metrics']['xgboost']['pr_auc']:.3f}",
    f"base rate {card['metrics']['xgboost']['prevalence']:.1%}",
)
c3.metric(
    "Brier score",
    f"{card['metrics']['xgboost']['brier']:.4f}",
    "lower is better",
    delta_color="off",
)
c4.metric(
    "Recall @ threshold",
    f"{card['operating_point']['recall']:.1%}",
    f"precision {card['operating_point']['precision']:.1%}",
    delta_color="off",
)

tabs = st.tabs(
    [
        "Score an applicant",
        "Adverse action",
        "Model card",
        "Fair-lending audit",
        "Drift monitor",
        "API",
    ]
)


# ── Score ────────────────────────────────────────────────────────────────────
with tabs[0]:
    left, right = st.columns([1, 1.35])
    with left:
        st.subheader("Applicant")
        idx = st.selectbox(
            "Held-out account",
            range(len(samples)),
            format_func=lambda i: f"Account #{i + 1} — model risk {samples[i]['_risk']:.1%}",
        )
        base = {k: v for k, v in samples[idx].items() if k != "_risk"}

        st.markdown("**Adjust the profile**")
        base["util_current"] = st.slider(
            "Current utilization", 0.0, 1.5, float(base["util_current"]), 0.01
        )
        base["util_mean"] = st.slider(
            "Mean utilization (6 mo)", 0.0, 1.5, float(base["util_mean"]), 0.01
        )
        base["delinq_current"] = st.slider(
            "Current delinquency (months past due)", -2, 9, int(base["delinq_current"])
        )
        base["delinq_max"] = st.slider("Worst delinquency (6 mo)", 0, 9, int(base["delinq_max"]))
        base["months_since_delinq"] = st.slider(
            "Months since last delinquency", 0, 6, int(base["months_since_delinq"])
        )
        base["pay_ratio_mean"] = st.slider(
            "Mean payment ratio", 0.0, 2.0, float(base["pay_ratio_mean"]), 0.01
        )
        base["limit_bal"] = st.number_input(
            "Credit limit (NT$)", 10000.0, 1000000.0, float(base["limit_bal"]), 10000.0
        )

    result = post("/score", base)

    with right:
        prob = result["probability_of_default"]
        approved = result["decision"] == "approve"
        st.subheader("Decision")
        fig = go.Figure(
            go.Indicator(
                mode="gauge+number",
                value=prob * 100,
                number={"suffix": "%", "font": {"size": 40}},
                title={
                    "text": f"Probability of default &nbsp;·&nbsp; <b>{result['risk_band']}</b>"
                },
                gauge={
                    "axis": {"range": [0, 100]},
                    "bar": {"color": GOOD if approved else DANGER, "thickness": 0.75},
                    "steps": [
                        {"range": [0, 10], "color": "rgba(5,150,105,.14)"},
                        {"range": [10, 25], "color": "rgba(234,179,8,.14)"},
                        {"range": [25, 50], "color": "rgba(249,115,22,.16)"},
                        {"range": [50, 100], "color": "rgba(220,38,38,.16)"},
                    ],
                    "threshold": {
                        "line": {"color": MUTED, "width": 3},
                        "thickness": 0.85,
                        "value": result["threshold"] * 100,
                    },
                },
            )
        )
        fig.update_layout(height=260, margin=dict(t=60, b=10, l=30, r=30))
        st.plotly_chart(fig, width="stretch")

        badge = "APPROVE" if approved else "DECLINE"
        colour = GOOD if approved else DANGER
        st.markdown(
            f"<h3 style='color:{colour};margin:0'>{badge}</h3>"
            f"<span style='color:{MUTED}'>Threshold {result['threshold']:.1%} · "
            f"scored in {result['latency_ms']:.1f} ms</span>",
            unsafe_allow_html=True,
        )

        st.markdown("#### Why — SHAP contributions")
        factors = result["explanation"]["top_factors"]
        f = pd.DataFrame(factors).sort_values("contribution")
        bar = go.Figure(
            go.Bar(
                x=f["contribution"],
                y=f["feature"],
                orientation="h",
                marker_color=[DANGER if c > 0 else GOOD for c in f["contribution"]],
                hovertemplate="%{y}: %{x:+.3f} log-odds<extra></extra>",
            )
        )
        bar.update_layout(
            height=320,
            margin=dict(t=10, b=30, l=10, r=10),
            xaxis_title="← lowers risk · contribution (log-odds) · raises risk →",
        )
        st.plotly_chart(bar, width="stretch")


# ── Adverse action ───────────────────────────────────────────────────────────
with tabs[1]:
    st.subheader("ECOA / Regulation B adverse-action notice")
    st.markdown(
        "<div class='cl-note'>Reason codes are derived from SHAP contributions — "
        "deterministic and auditable. The language model only rewrites those fixed "
        "reasons into prose; it can never introduce a reason of its own, and the "
        "service falls back to a template when no API key is configured.</div>",
        unsafe_allow_html=True,
    )
    st.write("")
    notice = post("/adverse-action", base)
    a, b = st.columns([1, 1])
    with a:
        st.markdown(
            f"**Decision:** `{notice['decision']}`  \n"
            f"**Probability of default:** {notice['probability_of_default']:.1%}"
        )
        if notice["principal_reasons"]:
            st.markdown("**Principal reasons**")
            for i, r in enumerate(notice["principal_reasons"], 1):
                st.markdown(
                    f"{i}. {r['statement']}  \n"
                    f"<span style='color:{MUTED};font-size:.85rem'>"
                    f"{r['feature']} · SHAP {r['contribution']:+.3f}</span>",
                    unsafe_allow_html=True,
                )
        else:
            st.info("Approved — no adverse-action reasons required.")
    with b:
        st.markdown("**Notice text**")
        st.text_area("notice", notice["notice"], height=230, label_visibility="collapsed")
        st.caption(f"Generated by: `{notice['notice_source']}`")


# ── Model card ───────────────────────────────────────────────────────────────
with tabs[2]:
    st.subheader("Model card")
    st.markdown(f"**{card['model']}** — {card['task']}  \nDataset: {card['dataset']}")

    m1, m2 = st.columns(2)
    with m1:
        st.markdown("##### Calibration reliability")
        cal = pd.DataFrame(card["calibration_curve"])
        rel = go.Figure()
        rel.add_trace(
            go.Scatter(
                x=[0, cal["mean_predicted"].max()],
                y=[0, cal["mean_predicted"].max()],
                mode="lines",
                name="perfect",
                line=dict(dash="dash", color=MUTED),
            )
        )
        rel.add_trace(
            go.Scatter(
                x=cal["mean_predicted"],
                y=cal["observed_rate"],
                mode="lines+markers",
                name="model",
                line=dict(color=ACCENT, width=3),
            )
        )
        rel.update_layout(
            height=330,
            margin=dict(t=10, b=40, l=10, r=10),
            xaxis_title="mean predicted probability",
            yaxis_title="observed default rate",
        )
        st.plotly_chart(rel, width="stretch")

        sel = card["calibration_selection"]
        st.markdown(f"Calibration method selected: **{sel['selected']}**")
        st.dataframe(
            pd.DataFrame(sel["candidates"]).rename(
                columns={"method": "Method", "oof_brier": "Out-of-fold Brier"}
            ),
            hide_index=True,
            width="stretch",
        )
        st.caption(
            "Isotonic, Platt and identity were compared by out-of-fold Brier on the "
            "validation split; the winner is shipped. Forcing a transform onto an "
            "already-calibrated model makes it worse."
        )

    with m2:
        st.markdown("##### Global feature importance (mean |SHAP|)")
        imp = pd.DataFrame(
            list(card["global_importance"].items())[:12], columns=["feature", "importance"]
        ).sort_values("importance")
        gi = go.Figure(
            go.Bar(x=imp["importance"], y=imp["feature"], orientation="h", marker_color=ACCENT)
        )
        gi.update_layout(
            height=430, margin=dict(t=10, b=30, l=10, r=10), xaxis_title="mean |SHAP| (log-odds)"
        )
        st.plotly_chart(gi, width="stretch")

    st.markdown("##### Performance")
    st.dataframe(
        pd.DataFrame(
            [
                {"Model": "Logistic regression (baseline)", **card["metrics"]["baseline_logreg"]},
                {"Model": "XGBoost (shipped)", **card["metrics"]["xgboost"]},
            ]
        ).round(4),
        hide_index=True,
        width="stretch",
    )

    op = card["operating_point"]
    st.markdown(
        f"**Operating point** — threshold {op['threshold']:.3f}, chosen by minimising "
        f"expected cost with a false negative weighted 4x a false positive. "
        f"Precision {op['precision']:.1%} · Recall {op['recall']:.1%} · F1 {op['f1']:.3f} "
        f"(TP {op['tp']} · FP {op['fp']} · FN {op['fn']} · TN {op['tn']})."
    )


# ── Fairness ─────────────────────────────────────────────────────────────────
with tabs[3]:
    st.subheader("Fair-lending audit")
    st.markdown(f"<div class='cl-note'>{card['compliance_note']}</div>", unsafe_allow_html=True)
    st.write("")
    summary = card["fairness"]["summary"]
    cols = st.columns(len(summary))
    for col, (slice_name, gaps) in zip(cols, summary.items(), strict=False):
        col.metric(
            f"{slice_name} — recall gap",
            f"{gaps['recall_gap']:.4f}",
            f"AUC gap {gaps['auc_gap']:.4f}",
            delta_color="off",
        )

    for slice_name in ["sex", "marriage", "age_bucket", "education"]:
        rows = card["fairness"].get(slice_name)
        if not rows:
            continue
        st.markdown(f"##### {slice_name}")
        df = pd.DataFrame(rows).round(4)
        st.dataframe(df, hide_index=True, width="stretch")
    st.caption(
        "Groups with fewer than 100 accounts are withheld — small-sample estimates are "
        "unstable and risk re-identification."
    )


# ── Drift ────────────────────────────────────────────────────────────────────
with tabs[4]:
    st.subheader("Population stability monitor")
    st.markdown(
        "Compares a live batch against the training distribution. "
        "PSI ≥ 0.10 warns, ≥ 0.20 alerts — the standard credit-risk thresholds."
    )
    shift = st.slider(
        "Simulate a portfolio shift — inflate utilization by",
        0.0,
        1.0,
        0.0,
        0.05,
        help="Pushes the batch away from the training distribution.",
    )
    batch = []
    for s in samples:
        row = {k: v for k, v in s.items() if k != "_risk"}
        row["util_current"] = min(row["util_current"] * (1 + shift), 1.5)
        row["util_mean"] = min(row["util_mean"] * (1 + shift), 1.5)
        row["util_max"] = min(row["util_max"] * (1 + shift), 1.5)
        batch.append(row)

    report = post("/monitoring/drift", {"applicants": batch})
    status = report["overall_status"]
    colour = {"ok": GOOD, "warn": "#d97706", "alert": DANGER}[status]
    st.markdown(f"<h4 style='color:{colour}'>Status: {status.upper()}</h4>", unsafe_allow_html=True)
    d = pd.DataFrame(report["features"])
    st.dataframe(d, hide_index=True, width="stretch", height=320)


# ── API ──────────────────────────────────────────────────────────────────────
with tabs[5]:
    st.subheader("Service API")
    st.markdown(
        "The console is a client of this API — every number above came over HTTP. "
        "Endpoints: `/health` · `/model/card` · `/score` · `/score/batch` · "
        "`/adverse-action` · `/monitoring/drift` · `/samples`"
    )
    payloads = [{k: v for k, v in s.items() if k != "_risk"} for s in samples]
    bench = post("/score/batch", {"applicants": payloads})
    b1, b2, b3 = st.columns(3)
    b1.metric("Batch size", bench["count"])
    b2.metric("Latency", f"{bench['latency_ms']:.1f} ms")
    b3.metric("Throughput", f"{bench['throughput_per_s']:,.0f} /s")

    st.markdown("**POST /score — request**")
    st.code(json.dumps(base, indent=2)[:900], language="json")
    st.markdown("**POST /score — response**")
    st.code(json.dumps(result, indent=2)[:1400], language="json")

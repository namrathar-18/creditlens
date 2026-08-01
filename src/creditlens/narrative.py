"""Plain-English adverse-action narrative.

Regulation B requires the principal reasons for denial to be stated in terms
the applicant can understand. The reason codes themselves are always derived
from SHAP (deterministic, auditable); the LLM only rewrites those fixed
reasons into prose. It is never given the freedom to invent a reason, and the
service degrades to a template when no API key is present — so the hosted demo
works with or without one.
"""

from __future__ import annotations

import os

import httpx

GEMINI_URL = (
    "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.0-flash:generateContent"
)

SYSTEM_RULES = """You write adverse-action notices for a consumer lender.
Rules:
- Use ONLY the reasons supplied. Never add, infer, or speculate about a reason.
- Do not mention age, sex, race, marital status, or national origin.
- Neutral, factual, respectful. Second person ("your account").
- 3-5 sentences. No greeting, no signature, no bullet points.
- State that the decision was based on information in the credit file, list the
  principal reasons in plain language, and note the applicant may request
  further detail."""


def _template(decision: str, reasons: list[dict], probability: float) -> str:
    """Deterministic fallback — always available, fully auditable."""
    if decision == "approve":
        return (
            f"This application was approved. The model estimates a {probability:.1%} "
            "probability of default in the next billing cycle, which is below the "
            "current decision threshold. The account profile shows no factors that "
            "would place it outside acceptable risk tolerance at this time."
        )
    listed = "; ".join(r["statement"].lower() for r in reasons) or "insufficient credit history"
    return (
        "We are unable to approve this application at this time. The decision was "
        f"based on information contained in the credit file, which indicates a "
        f"{probability:.1%} estimated probability of default in the next billing "
        f"cycle. The principal reasons for this decision are: {listed}. You have the "
        "right to request a statement of the specific reasons for this decision "
        "within 60 days."
    )


def generate(decision: str, reasons: list[dict], probability: float, timeout: float = 12.0) -> dict:
    """Return {text, source}. Falls back to the template on any failure."""
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        return {"text": _template(decision, reasons, probability), "source": "template"}

    listed = "\n".join(f"- {r['statement']}" for r in reasons)
    prompt = (
        f"{SYSTEM_RULES}\n\nDecision: {decision}\n"
        f"Estimated probability of default: {probability:.1%}\n"
        f"Principal reasons (use only these):\n{listed}\n\nWrite the notice."
    )
    try:
        resp = httpx.post(
            GEMINI_URL,
            params={"key": api_key},
            json={
                "contents": [{"parts": [{"text": prompt}]}],
                "generationConfig": {"temperature": 0.2, "maxOutputTokens": 300},
            },
            timeout=timeout,
        )
        resp.raise_for_status()
        text = resp.json()["candidates"][0]["content"]["parts"][0]["text"].strip()
        if not text:
            raise ValueError("empty completion")
        return {"text": text, "source": "gemini-2.0-flash"}
    except Exception:
        # Never fail a lending decision because an LLM was unavailable.
        return {"text": _template(decision, reasons, probability), "source": "template-fallback"}

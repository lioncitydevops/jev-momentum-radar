"""
Unified TypeSafe Jev System One Oracle Client.

Consolidates all parallel Noul/Choice/Score oracle calls, null-state anchoring (Section 4.2),
and graceful timeout/error handling into a single traced client.
"""

from typing import Any, Dict, Optional
import logging
import time
import requests

from .config import TYPESAFE_URL, DEFAULT_JEV_MODEL, DEFAULT_REQUEST_TIMEOUT_S, get_typesafe_api_key
from .observability import traced_node

logger = logging.getLogger("jev_radar.jev_client")


def build_standard_jev_ct_questions(
    domain_label: str = "microstructure and wave state",
    include_inverse_10m: bool = True,
    include_clarity_score: bool = True,
) -> Dict[str, Any]:
    """
    Builds the canonical Jev-CT parallel diagnostic questions (Algorithm 1, Line 4):
    - Parallel `prob_down_10m` (Noul) to measure live simplex coherence defect delta(x_t)
    - Ordinal 5-point `signal_clarity_score` (Score) to measure familiarity & regime quality kappa_MAD
    """
    q: Dict[str, Any] = {}
    if include_inverse_10m:
        q["prob_down_10m"] = {
            "type": "noul",
            "instructions": "What is the continuous probability that price will close lower 10 minutes from now (next 10 bars on 1m data)?",
        }
    if include_clarity_score:
        q["signal_clarity_score"] = {
            "type": "score",
            "instructions": (
                f"Rate how familiar, in-distribution, and clearly interpretable the current {domain_label} is "
                f"for making a directional forecast (0 = anomalous/OOD/uninformative, 4 = textbook clean regime)."
            ),
            "criteria": [
                "Anomalous / Out-of-Distribution / Pure Noise (0)",
                "Low Familiarity / High Microstructure Chop (1)",
                "Moderate Clarity / Mixed Indicators (2)",
                "High Clarity / Aligned Structure & Regime (3)",
                "Textbook Clean / Unambiguous In-Distribution Regime (4)",
            ],
        }
    return q


@traced_node(name="typesafe_jev_oracle_call", as_type="generation")
def query_jev_oracle(
    state_prompt: str,
    questions: Dict[str, Any],
    timeout: float = DEFAULT_REQUEST_TIMEOUT_S,
    model: str = DEFAULT_JEV_MODEL,
) -> Dict[str, Any]:
    """
    Executes one parallel TypeSafe Jev System One call (Algorithm 1, Line 4).
    Returns a normalized envelope:
        {"ok": bool, "answers": dict, "raw": dict, "latency_ms": float, "error": Optional[str]}
    Never raises unhandled exceptions so LangGraph guardrails can route cleanly.
    """
    api_key = get_typesafe_api_key()
    if not api_key:
        return {
            "ok": False,
            "answers": {},
            "raw": {},
            "latency_ms": 0.0,
            "error": "TYPESAFE_API_KEY not configured",
        }

    payload = {
        "model": model,
        "state": state_prompt,
        "questions": questions,
    }
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }

    t0 = time.perf_counter()
    try:
        resp = requests.post(TYPESAFE_URL, json=payload, headers=headers, timeout=timeout)
        resp.raise_for_status()
        data = resp.json()
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        answers = data.get("answers", {}) if isinstance(data, dict) else {}
        return {
            "ok": bool(answers),
            "answers": answers,
            "raw": data if isinstance(data, dict) else {},
            "latency_ms": latency_ms,
            "error": None if answers else "Empty answers payload from TypeSafe Jev",
        }
    except Exception as exc:
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        logger.warning(f"TypeSafe Jev call failed after {latency_ms}ms: {exc}")
        return {
            "ok": False,
            "answers": {},
            "raw": {},
            "latency_ms": latency_ms,
            "error": str(exc),
        }


@traced_node(name="typesafe_jev_null_state_anchor", as_type="tool")
def probe_null_state_anchor(
    horizon_label: str = "10 minutes",
    timeout: float = DEFAULT_REQUEST_TIMEOUT_S,
) -> Dict[str, Any]:
    """
    Phase 1 offline null-state anchoring (Section 4.2, Eq. 6, Algorithm 1 Lines 1-2):
    Queries Jev on the maximally uninformative null state x_null = '{}' with parallel
    Noul marginals (up, down) to estimate pi_syn_hat. Falls back safely to [0.5, 0.5].
    """
    null_questions = {
        "prob_up": {
            "type": "noul",
            "instructions": f"What is the probability that an unspecified asset closes higher over the next {horizon_label}?",
        },
        "prob_down": {
            "type": "noul",
            "instructions": f"What is the probability that an unspecified asset closes lower over the next {horizon_label}?",
        },
    }
    res = query_jev_oracle(state_prompt="{}", questions=null_questions, timeout=timeout)
    if not res["ok"]:
        return {"ok": False, "pi_syn_hat": [0.5, 0.5], "raw_null_r": [0.5, 0.5], "error": res["error"]}

    ans = res["answers"]
    r_up = float(ans.get("prob_up", {}).get("noul", 0.5))
    r_dn = float(ans.get("prob_down", {}).get("noul", 1.0 - r_up))

    from .jev_bayes import odds_space_bregman_projection
    proj = odds_space_bregman_projection([r_up, r_dn])
    return {
        "ok": True,
        "pi_syn_hat": [round(v, 4) for v in proj["p_star"]],
        "raw_null_r": [round(r_up, 4), round(r_dn, 4)],
        "null_delta": round(proj["delta"], 4),
        "latency_ms": res["latency_ms"],
    }

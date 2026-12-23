"""
Verification Suite for LangGraph Multi-Agent Orchestration & Langfuse Observability.
Tests:
1. Compiled LangGraph StateGraph execution path (normal Jev-CT fusion route).
2. Conditional guardrail routing when oracle fails/is unavailable (prior_fallback_guardrail).
3. Bregman OOD guardrail detection when parallel Noul marginals exhibit severe incoherence (delta > 0.35).
4. Post-fusion 6-Invariant Mathematical Evaluator & local Langfuse audit ring buffer.
5. FastAPI `/api/agent-health` endpoint schema and live trace reporting.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
for p in (str(ROOT), str(ROOT / "src")):
    if p not in sys.path:
        sys.path.insert(0, p)

from jev_radar.graph import HAS_LANGGRAPH, build_forecast_graph, run_forecast_workflow
from jev_radar.observability import get_langfuse_status, get_recent_agent_traces


def _sample_prior():
    return {
        "forward_1m": {"action": "LEAN_LONG", "prob_up": 0.55, "confidence": 0.68},
        "forward_10m": {"action": "STRONG_LONG", "prob_up": 0.60, "confidence": 0.75},
        "forward_30m": {"action": "LEAN_LONG", "prob_up": 0.57, "confidence": 0.72},
        "forward_1h": {"action": "LEAN_LONG", "prob_up": 0.56, "confidence": 0.74},
    }


def _sample_features():
    return {"price": 5850.0, "atr_14": 12.5, "daily_vol_est": 0.0004}


def test_langgraph_compiles_and_executes_normal_fusion_route():
    """Verify real LangGraph StateGraph compiles and runs all 5 expected nodes on clean oracle data."""
    assert HAS_LANGGRAPH, "langgraph must be installed and active"
    graph = build_forecast_graph()
    assert graph is not None

    answers = {
        "signal_1m_action": {"choice": "LEAN_LONG", "confidence": 0.72},
        "prob_up_1m": {"noul": 0.60},
        "signal_10m_action": {"choice": "STRONG_LONG", "confidence": 0.84},
        "prob_up_10m": {"noul": 0.70},
        "prob_down_10m": {"noul": 0.32},  # Slight 0.02 defect (clean)
        "signal_30m_action": {"choice": "LEAN_LONG", "confidence": 0.78},
        "prob_up_30m": {"noul": 0.65},
        "signal_1h_action": {"choice": "LEAN_LONG", "confidence": 0.76},
        "prob_up_1h": {"noul": 0.62},
        "signal_clarity_score": {"probabilities": [0.02, 0.05, 0.13, 0.60, 0.20]},
    }

    wf = run_forecast_workflow(
        asset_name="S&P 500 (SPX)",
        prior_res=_sample_prior(),
        features=_sample_features(),
        precomputed_answers=answers,
        model_variant="macro_full",
    )

    audit = wf["agent_audit"]
    assert audit["orchestrator"] == "langgraph_state_graph"
    assert audit["route_taken"] == "jev_ct_fusion"
    assert audit["nodes_executed"] == [
        "quantitative_prior_agent",
        "jev_oracle_agent",
        "bregman_audit_guardrail",
        "jev_ct_fusion_agent",
        "verify_and_score_evaluator",
    ]
    assert audit["invariants_passed"] is True, f"Failed invariants: {audit['failed_invariants']}"
    assert audit["ood_guardrail_triggered"] is False
    assert wf["bayes_result"]["engine"] == "JEV_CT_SYSTEM_ONE_R1"


def test_langgraph_conditional_prior_fallback_guardrail():
    """Verify conditional edge routes safely to prior_fallback_guardrail when oracle returns empty."""
    wf = run_forecast_workflow(
        asset_name="UST 10yr (TNX)",
        prior_res=_sample_prior(),
        features={"price": 4.25, "atr_14": 0.02},
        precomputed_answers={},
        model_variant="multi_horizon",
    )

    audit = wf["agent_audit"]
    assert audit["route_taken"] == "prior_fallback"
    assert audit["nodes_executed"] == [
        "quantitative_prior_agent",
        "jev_oracle_agent",
        "prior_fallback_guardrail",
        "verify_and_score_evaluator",
    ]
    assert audit["invariants_passed"] is True
    assert wf["oracle_ok"] is False


def test_langgraph_ood_bregman_guardrail_triggers_on_severe_inconsistency():
    """Verify Bregman guardrail flags severe OOD Noul incoherence (delta = 0.60 > 0.35) and tempers heavily."""
    answers = {
        "signal_10m_action": {"choice": "STRONG_LONG", "confidence": 0.80},
        "prob_up_10m": {"noul": 0.85},
        "prob_down_10m": {"noul": 0.75},  # Sum = 1.60 -> delta = 0.60!
        "signal_clarity_score": {"probabilities": [0.05, 0.10, 0.70, 0.10, 0.05]},
    }

    wf = run_forecast_workflow(
        asset_name="Brent Crude (BRENT)",
        prior_res=_sample_prior(),
        features={"price": 86.50, "atr_14": 0.35},
        precomputed_answers=answers,
        model_variant="MARITIME_TANKER_FORWARD_MODEL",
    )

    audit = wf["agent_audit"]
    assert audit["ood_guardrail_triggered"] is True
    assert audit["invariants_passed"] is True
    assert audit["diagnostics_10m"]["coherence_defect_delta"] >= 0.59
    # Severe defect must sharply temper gamma_ct
    assert audit["diagnostics_10m"]["gamma_ct"] < 0.30


def test_langfuse_status_and_local_trace_ring_buffer():
    """Verify Langfuse SDK availability, graceful mode reporting, and populated audit ring buffer."""
    status = get_langfuse_status()
    assert status["sdk_installed"] is True
    assert status["mode"] in ("langfuse_cloud_active", "local_ring_buffer_fallback")

    traces = get_recent_agent_traces(limit=5)
    assert len(traces) >= 1
    latest = traces[0]
    assert "timestamp_utc" in latest
    assert "invariants_passed" in latest
    assert "nodes_executed" in latest


def test_fastapi_agent_health_endpoint():
    """Verify `/api/agent-health` returns valid live orchestrator and Langfuse diagnostics."""
    from api.index import get_agent_health

    payload = get_agent_health(limit=10)
    assert payload["status"] == "success"
    assert payload["langgraph_installed"] is True
    assert payload["orchestrator"] == "langgraph_state_graph"
    assert payload["audit_summary"]["invariants_pass_rate"] == 1.0
    assert isinstance(payload["recent_traces"], list)


if __name__ == "__main__":
    tests = [
        ("LangGraph StateGraph Normal Fusion Route", test_langgraph_compiles_and_executes_normal_fusion_route),
        ("LangGraph Conditional Prior Fallback Guardrail", test_langgraph_conditional_prior_fallback_guardrail),
        ("LangGraph Bregman OOD Guardrail Trigger", test_langgraph_ood_bregman_guardrail_triggers_on_severe_inconsistency),
        ("Langfuse Status & Audit Ring Buffer", test_langfuse_status_and_local_trace_ring_buffer),
        ("FastAPI /api/agent-health Endpoint", test_fastapi_agent_health_endpoint),
    ]
    print("Running LangGraph & Langfuse Agentic Verification Suite...")
    for name, fn in tests:
        fn()
        print(f"✓ {name} passed.")
    print(f"\nALL {len(tests)} LANGGRAPH & LANGFUSE AGENT TESTS PASSED WITH 100% SUCCESS!")

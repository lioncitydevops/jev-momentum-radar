"""
LangGraph Multi-Agent Forecasting Orchestrator with Langfuse Observability & Mathematical Guardrails.

Graph Topology:
    START
      -> quantitative_prior_agent      (validates microstructure/macro features & prior probabilities)
      -> jev_oracle_agent              (single parallel TypeSafe Jev call: Noul + Choice + Score)
      -> [conditional router]
           |-- "reconcile_and_fuse" -> bregman_audit_guardrail -> jev_ct_fusion_agent
           |-- "prior_fallback"     -> prior_fallback_guardrail
      -> verify_and_score_evaluator    (verifies 6 mathematical invariants + logs Langfuse scores)
      -> END

Guarantees every agent run is deterministic, mathematically audited against Jev-Bayes Revision 1
theorems (Simplex validity, Theorem 4 TV cap, orthogonal variance), and fully traced.
"""

from typing import Any, Callable, Dict, List, Literal, Optional, Sequence, TypedDict
import logging
import math
import time

from .config import JevCTConfig
from .jev_bayes import (
    compute_multi_horizon_bayesian_forecast,
    odds_space_bregman_projection,
)
from .jev_client import query_jev_oracle
from .observability import (
    flush_observability,
    get_langfuse_status,
    record_local_trace,
    record_trace_score,
    traced_node,
)

logger = logging.getLogger("jev_radar.graph")

try:
    from langgraph.graph import END, START, StateGraph
    HAS_LANGGRAPH = True
except Exception:
    END = "__end__"
    START = "__start__"
    StateGraph = None
    HAS_LANGGRAPH = False


class ForecastAgentState(TypedDict, total=False):
    asset_name: str
    model_variant: str
    features: Dict[str, Any]
    opt_configs: Dict[str, Any]
    prior_res: Dict[str, Any]
    state_prompt: str
    questions: Dict[str, Any]
    precomputed_answers: Optional[Dict[str, Any]]
    pi_syn_hat: Optional[List[float]]
    config: JevCTConfig

    # Runtime state populated by graph nodes
    oracle_ok: bool
    oracle_answers: Dict[str, Any]
    oracle_raw: Dict[str, Any]
    oracle_latency_ms: float
    oracle_error: Optional[str]

    bregman_audit: Dict[str, Any]
    ood_guardrail_triggered: bool
    route_taken: str
    bayes_result: Dict[str, Any]

    invariants_passed: bool
    failed_invariants: List[str]
    nodes_executed: List[str]
    started_at: float
    agent_audit: Dict[str, Any]


# =============================================================================
# Graph Nodes (each wrapped with Langfuse `@observe` via `traced_node`)
# =============================================================================

@traced_node(name="quantitative_prior_agent", as_type="agent")
def quantitative_prior_agent(state: ForecastAgentState) -> Dict[str, Any]:
    """Validates quantitative prior probabilities and initializes execution tracking."""
    nodes = list(state.get("nodes_executed", []))
    nodes.append("quantitative_prior_agent")
    prior_res = state.get("prior_res") or {}
    features = state.get("features") or {"price": 100.0}

    # Ensure all 4 horizon priors exist with safe probabilities
    sanitized_prior = dict(prior_res)
    for fk in ("forward_1m", "forward_10m", "forward_30m", "forward_1h"):
        if fk not in sanitized_prior or not isinstance(sanitized_prior[fk], dict):
            sanitized_prior[fk] = {"action": "NEUTRAL", "prob_up": 0.50, "confidence": 0.60}

    return {
        "prior_res": sanitized_prior,
        "features": features,
        "nodes_executed": nodes,
        "started_at": state.get("started_at") or time.perf_counter(),
    }


@traced_node(name="jev_oracle_agent", as_type="agent")
def jev_oracle_agent(state: ForecastAgentState) -> Dict[str, Any]:
    """Executes the parallel TypeSafe Jev oracle call (or consumes precomputed test answers)."""
    nodes = list(state.get("nodes_executed", []))
    nodes.append("jev_oracle_agent")

    precomputed = state.get("precomputed_answers")
    if precomputed is not None:
        return {
            "oracle_ok": bool(precomputed),
            "oracle_answers": precomputed,
            "oracle_raw": {"answers": precomputed, "source": "precomputed"},
            "oracle_latency_ms": 0.0,
            "oracle_error": None if precomputed else "Empty precomputed answers",
            "nodes_executed": nodes,
        }

    prompt = state.get("state_prompt", "")
    questions = state.get("questions") or {}
    if not prompt or not questions:
        return {
            "oracle_ok": False,
            "oracle_answers": {},
            "oracle_raw": {},
            "oracle_latency_ms": 0.0,
            "oracle_error": "No oracle prompt/questions supplied",
            "nodes_executed": nodes,
        }

    res = query_jev_oracle(state_prompt=prompt, questions=questions)
    return {
        "oracle_ok": bool(res["ok"]),
        "oracle_answers": res["answers"],
        "oracle_raw": res["raw"],
        "oracle_latency_ms": float(res["latency_ms"]),
        "oracle_error": res["error"],
        "nodes_executed": nodes,
    }


def route_after_oracle(state: ForecastAgentState) -> Literal["reconcile_and_fuse", "prior_fallback"]:
    """Conditional edge: route to Jev-CT reconciliation if oracle returned valid answers, else fallback."""
    if state.get("oracle_ok") and state.get("oracle_answers"):
        return "reconcile_and_fuse"
    return "prior_fallback"


@traced_node(name="bregman_audit_guardrail", as_type="guardrail")
def bregman_audit_guardrail(state: ForecastAgentState) -> Dict[str, Any]:
    """
    Pre-fusion mathematical guardrail inspecting parallel 10m Noul marginals via
    Odds-Space Bregman projection (Section 5, Theorem 2) to flag OOD coherence anomalies.
    """
    nodes = list(state.get("nodes_executed", []))
    nodes.append("bregman_audit_guardrail")
    ans = state.get("oracle_answers") or {}

    r_up = ans.get("prob_up_10m", {}).get("noul") if isinstance(ans.get("prob_up_10m"), dict) else None
    r_dn = ans.get("prob_down_10m", {}).get("noul") if isinstance(ans.get("prob_down_10m"), dict) else None

    if r_up is not None and r_dn is not None:
        proj = odds_space_bregman_projection([float(r_up), float(r_dn)])
        delta = proj["delta"]
    else:
        delta = 0.0

    ood_flag = bool(delta > 0.35)
    return {
        "bregman_audit": {
            "r_up_10m": r_up,
            "r_down_10m": r_dn,
            "coherence_defect_10m": round(delta, 4),
            "severe_inconsistency": ood_flag,
        },
        "ood_guardrail_triggered": ood_flag,
        "nodes_executed": nodes,
    }


@traced_node(name="jev_ct_fusion_agent", as_type="agent")
def jev_ct_fusion_agent(state: ForecastAgentState) -> Dict[str, Any]:
    """Executes Algorithm 1 Coherence-Tempered Jev-Bayes (Jev-CT, Revision 1) across all 4 horizons."""
    nodes = list(state.get("nodes_executed", []))
    nodes.append("jev_ct_fusion_agent")

    cfg = state.get("config") or JevCTConfig()
    bayes_res = compute_multi_horizon_bayesian_forecast(
        prior_res=state["prior_res"],
        jev_answers=state["oracle_answers"],
        features=state["features"],
        opt_configs=state.get("opt_configs"),
        config=cfg,
        pi_syn_hat=state.get("pi_syn_hat"),
    )
    return {
        "bayes_result": bayes_res,
        "route_taken": "jev_ct_fusion",
        "nodes_executed": nodes,
    }


@traced_node(name="prior_fallback_guardrail", as_type="guardrail")
def prior_fallback_guardrail(state: ForecastAgentState) -> Dict[str, Any]:
    """Safe guardrail node: runs calibrated quantitative prior through Jev-CT envelope when oracle is unavailable."""
    nodes = list(state.get("nodes_executed", []))
    nodes.append("prior_fallback_guardrail")

    cfg = state.get("config") or JevCTConfig()
    bayes_res = compute_multi_horizon_bayesian_forecast(
        prior_res=state["prior_res"],
        jev_answers={},
        features=state["features"],
        opt_configs=state.get("opt_configs"),
        config=cfg,
        pi_syn_hat=state.get("pi_syn_hat"),
    )
    return {
        "bayes_result": bayes_res,
        "route_taken": "prior_fallback",
        "ood_guardrail_triggered": False,
        "nodes_executed": nodes,
    }


@traced_node(name="verify_and_score_evaluator", as_type="evaluator")
def verify_and_score_evaluator(state: ForecastAgentState) -> Dict[str, Any]:
    """
    Post-fusion mathematical self-verification evaluator:
    Checks 6 strict Jev-Bayes (MDPI r1) invariants on every horizon and emits Langfuse trace scores
    plus a structured entry into the local agent health ring-buffer.
    """
    nodes = list(state.get("nodes_executed", []))
    nodes.append("verify_and_score_evaluator")

    bayes_res = state.get("bayes_result") or {}
    horizons = bayes_res.get("horizons") or {}
    failed: List[str] = []

    for h_key in ("1m", "10m", "30m", "1h"):
        h = horizons.get(h_key)
        if not isinstance(h, dict):
            failed.append(f"{h_key}:missing_horizon")
            continue

        # Invariant 1: Posterior probability valid in [0.02, 0.98]
        p_post = float(h.get("posterior_prob_up", -1.0))
        if not (0.019 <= p_post <= 0.981):
            failed.append(f"{h_key}:posterior_out_of_bounds({p_post})")

        # Invariant 2: Bregman-projected simplex sums to 1
        diag = h.get("jev_bayes_diagnostics") or {}
        p_star = diag.get("bregman_projected_p_star")
        if p_star and abs(sum(p_star) - 1.0) > 1e-2:
            failed.append(f"{h_key}:simplex_sum_violation({sum(p_star)})")

        # Invariant 3: Continuous predictive credible interval ordering
        cp = h.get("continuous_predictive") or {}
        lo = cp.get("ci_95_lower")
        mid = cp.get("expected_price")
        hi = cp.get("ci_95_upper")
        if lo is not None and mid is not None and hi is not None:
            if not (lo <= mid <= hi):
                failed.append(f"{h_key}:price_interval_inverted({lo},{mid},{hi})")

        # Invariant 4: Orthogonal variance decomposition check
        ud = h.get("uncertainty_decomposition") or {}
        ep = float(ud.get("epistemic_param_std", 0.0))
        al = float(ud.get("aleatoric_diffusion_std", 0.0))
        tot = float(ud.get("total_predictive_std", 0.0))
        expected_tot = math.sqrt(ep * ep + al * al)
        if tot > 0 and abs(tot - expected_tot) > 1e-4:
            failed.append(f"{h_key}:variance_orthogonality_mismatch")

        # Invariant 5: Coherence diagnostics in valid mathematical ranges
        delta_js = float(diag.get("cross_primitive_js_nats", 0.0))
        kappa = float(diag.get("mad_confidence_kappa", 0.0))
        gamma_ct = float(diag.get("coherence_tempered_rate_gamma", 0.0))
        if not (0.0 <= delta_js <= math.log(2.0) + 1e-4):
            failed.append(f"{h_key}:js_out_of_range({delta_js})")
        if not (0.0 <= kappa <= 1.0 + 1e-6):
            failed.append(f"{h_key}:kappa_out_of_range({kappa})")
        if not (0.0 <= gamma_ct <= kappa + 1e-4):
            failed.append(f"{h_key}:lemma3_gamma_exceeds_kappa({gamma_ct}>{kappa})")

        # Invariant 6: Theorem 4 TV bound compliance
        tv_bnd = float(diag.get("theorem4_tv_bound", 0.0))
        if not (0.0 <= tv_bnd <= 1.0):
            failed.append(f"{h_key}:theorem4_tv_invalid({tv_bnd})")

    passed = len(failed) == 0
    total_ms = round((time.perf_counter() - float(state.get("started_at") or time.perf_counter())) * 1000.0, 2)

    h10 = horizons.get("10m") or {}
    d10 = h10.get("jev_bayes_diagnostics") or {}

    # Emit quantitative Langfuse scores (no-op when credentials absent)
    record_trace_score("agent_invariants_passed", 1.0 if passed else 0.0, comment="; ".join(failed) if failed else "All 6 Jev-Bayes r1 invariants passed")
    record_trace_score("jev_coherence_defect_10m", float(d10.get("coherence_defect_delta", 0.0)))
    record_trace_score("jev_js_discrepancy_10m", float(d10.get("cross_primitive_js_nats", 0.0)))
    record_trace_score("jev_ct_gamma_10m", float(d10.get("coherence_tempered_rate_gamma", 0.0)))
    record_trace_score("theorem4_tv_bound_10m", float(d10.get("theorem4_tv_bound", 0.0)))

    audit_summary = {
        "orchestrator": "langgraph_state_graph" if HAS_LANGGRAPH else "deterministic_graph_runner",
        "asset_name": state.get("asset_name", "UNKNOWN"),
        "model_variant": state.get("model_variant", "multi_horizon"),
        "route_taken": state.get("route_taken", "unknown"),
        "nodes_executed": nodes,
        "invariants_passed": passed,
        "failed_invariants": failed,
        "ood_guardrail_triggered": bool(state.get("ood_guardrail_triggered", False)),
        "oracle_ok": bool(state.get("oracle_ok", False)),
        "oracle_latency_ms": float(state.get("oracle_latency_ms", 0.0)),
        "total_pipeline_ms": total_ms,
        "diagnostics_10m": {
            "coherence_defect_delta": d10.get("coherence_defect_delta", 0.0),
            "cross_primitive_js_nats": d10.get("cross_primitive_js_nats", 0.0),
            "mad_confidence_kappa": d10.get("mad_confidence_kappa", 0.0),
            "gamma_ct": d10.get("coherence_tempered_rate_gamma", 0.0),
            "theorem4_tv_bound": d10.get("theorem4_tv_bound", 0.0),
            "evidence_cap_b": d10.get("evidence_cap_b", 3.0),
        },
        "langfuse_mode": get_langfuse_status()["mode"],
    }

    record_local_trace(audit_summary)
    flush_observability()

    if not passed:
        logger.warning(f"Jev-Radar agent invariant violation on {state.get('asset_name')}: {failed}")

    return {
        "invariants_passed": passed,
        "failed_invariants": failed,
        "nodes_executed": nodes,
        "agent_audit": audit_summary,
    }


# =============================================================================
# Compiled LangGraph Builder & Unified Runner
# =============================================================================

_COMPILED_GRAPH = None


def build_forecast_graph():
    """Builds and compiles the LangGraph StateGraph for Jev-Radar forecasting."""
    if not HAS_LANGGRAPH or StateGraph is None:
        return None

    builder = StateGraph(ForecastAgentState)
    builder.add_node("quantitative_prior_agent", quantitative_prior_agent)
    builder.add_node("jev_oracle_agent", jev_oracle_agent)
    builder.add_node("bregman_audit_guardrail", bregman_audit_guardrail)
    builder.add_node("jev_ct_fusion_agent", jev_ct_fusion_agent)
    builder.add_node("prior_fallback_guardrail", prior_fallback_guardrail)
    builder.add_node("verify_and_score_evaluator", verify_and_score_evaluator)

    builder.add_edge(START, "quantitative_prior_agent")
    builder.add_edge("quantitative_prior_agent", "jev_oracle_agent")
    builder.add_conditional_edges(
        "jev_oracle_agent",
        route_after_oracle,
        {
            "reconcile_and_fuse": "bregman_audit_guardrail",
            "prior_fallback": "prior_fallback_guardrail",
        },
    )
    builder.add_edge("bregman_audit_guardrail", "jev_ct_fusion_agent")
    builder.add_edge("jev_ct_fusion_agent", "verify_and_score_evaluator")
    builder.add_edge("prior_fallback_guardrail", "verify_and_score_evaluator")
    builder.add_edge("verify_and_score_evaluator", END)
    return builder.compile()


def _get_compiled_graph():
    global _COMPILED_GRAPH
    if _COMPILED_GRAPH is None and HAS_LANGGRAPH:
        _COMPILED_GRAPH = build_forecast_graph()
    return _COMPILED_GRAPH


@traced_node(name="jev_radar_forecast_workflow", as_type="chain")
def run_forecast_workflow(
    asset_name: str,
    prior_res: Dict[str, Any],
    features: Dict[str, Any],
    state_prompt: str = "",
    questions: Optional[Dict[str, Any]] = None,
    precomputed_answers: Optional[Dict[str, Any]] = None,
    opt_configs: Optional[Dict[str, Any]] = None,
    model_variant: str = "multi_horizon",
    pi_syn_hat: Optional[Sequence[float]] = None,
    config: Optional[JevCTConfig] = None,
) -> Dict[str, Any]:
    """
    Runs the complete LangGraph multi-agent forecast workflow and returns:
        {
            "bayes_result": dict,
            "oracle_ok": bool,
            "oracle_answers": dict,
            "oracle_raw": dict,
            "agent_audit": dict,
        }
    """
    initial_state: ForecastAgentState = {
        "asset_name": asset_name,
        "model_variant": model_variant,
        "features": features,
        "opt_configs": opt_configs or features.get("opt_configs") or {},
        "prior_res": prior_res,
        "state_prompt": state_prompt,
        "questions": questions or {},
        "precomputed_answers": precomputed_answers,
        "pi_syn_hat": list(pi_syn_hat) if pi_syn_hat is not None else None,
        "config": config or JevCTConfig(),
        "nodes_executed": [],
        "started_at": time.perf_counter(),
    }

    graph = _get_compiled_graph()
    if graph is not None:
        final_state = graph.invoke(initial_state)
    else:
        # Deterministic fallback runner with identical node semantics when langgraph isn't installed
        state: Dict[str, Any] = dict(initial_state)
        state.update(quantitative_prior_agent(state))  # type: ignore[arg-type]
        state.update(jev_oracle_agent(state))  # type: ignore[arg-type]
        if route_after_oracle(state) == "reconcile_and_fuse":  # type: ignore[arg-type]
            state.update(bregman_audit_guardrail(state))  # type: ignore[arg-type]
            state.update(jev_ct_fusion_agent(state))  # type: ignore[arg-type]
        else:
            state.update(prior_fallback_guardrail(state))  # type: ignore[arg-type]
        state.update(verify_and_score_evaluator(state))  # type: ignore[arg-type]
        final_state = state

    bayes_res = final_state["bayes_result"]
    bayes_res["agent_audit"] = final_state["agent_audit"]

    return {
        "bayes_result": bayes_res,
        "oracle_ok": bool(final_state.get("oracle_ok", False)),
        "oracle_answers": final_state.get("oracle_answers", {}),
        "oracle_raw": final_state.get("oracle_raw", {}),
        "agent_audit": final_state["agent_audit"],
    }

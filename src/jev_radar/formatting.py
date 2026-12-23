"""
Shared Signal Formatting & Horizon Packing Utilities.
Eliminates repeated horizon dict construction across multi_horizon, macro, maritime, and API modules.
"""

from typing import Any, Dict, Tuple


def map_action_badge_color(action: str) -> Tuple[str, str, str]:
    """Maps a raw action label (e.g. STRONG_LONG) to (display_label, css_badge_class, hex_color)."""
    act = str(action or "NEUTRAL").upper()
    if "STRONG_LONG" in act or "STRONG_BUY" in act:
        return "STRONG LONG", "card-buy", "#00ff88"
    if "LEAN_LONG" in act:
        return "LEAN LONG", "card-buy", "#22c55e"
    if "BUY" in act or "LONG" in act:
        return "BUY", "card-buy", "#00ff88"
    if "STRONG_SHORT" in act or "STRONG_SELL" in act:
        return "STRONG SHORT", "card-sell", "#ff4d6d"
    if "LEAN_SHORT" in act:
        return "LEAN SHORT", "card-sell", "#ef4444"
    if "SELL" in act or "SHORT" in act:
        return "SELL", "card-sell", "#ff4d6d"
    return "NEUTRAL", "card-neutral", "#ffd166"


def pack_horizon_signal(
    bayes_h: Dict[str, Any],
    indicative_h: Dict[str, Any],
    horizon_label: str,
) -> Dict[str, Any]:
    """
    Uniformly packs a single horizon payload combining Bayesian posterior metrics,
    Jev-CT diagnostics, uncertainty decomposition, and indicative price targets.
    """
    pred_dist = bayes_h.get("continuous_predictive") or bayes_h.get("predictive_distribution") or {}
    return {
        "horizon": horizon_label,
        "action": bayes_h.get("action", "NEUTRAL"),
        "prob_up": round(float(bayes_h.get("prob_up", 0.50)), 4),
        "confidence": round(float(bayes_h.get("jev_confidence", 0.70)), 4),
        **indicative_h,
        "bayes_factor": bayes_h.get("bayes_factor"),
        "evidence_badge": bayes_h.get("evidence_badge"),
        "evidence_color": bayes_h.get("evidence_color"),
        "ci_95": bayes_h.get("beta_posterior", {}).get("ci_95"),
        "credible_price_interval": pred_dist.get("credible_price_interval_95"),
        "uncertainty_decomposition": bayes_h.get("uncertainty_decomposition"),
        "jev_bayes_diagnostics": bayes_h.get("jev_bayes_diagnostics"),
        "epistemic_entropy_bits": bayes_h.get("epistemic_entropy_bits"),
    }

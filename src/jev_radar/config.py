"""
Centralized configuration and hyperparameters for Jev-Radar & Jev-Bayes (MDPI r1).
Single source of truth for oracle endpoints, Jev-CT tempering parameters, and horizon maps.
"""

from dataclasses import dataclass
from typing import Dict, Tuple
import os
from dotenv import load_dotenv

load_dotenv()

TYPESAFE_URL: str = os.getenv("TYPESAFE_URL", "https://api.typesafe.ai/v1/systemone").strip()
DEFAULT_JEV_MODEL: str = os.getenv("TYPESAFE_JEV_MODEL", "jev-latest").strip()
DEFAULT_REQUEST_TIMEOUT_S: float = float(os.getenv("TYPESAFE_TIMEOUT_S", "5.0"))

# Financial comparative advantage scaling across forecast horizons (minutes -> gamma_tau)
HORIZON_SEMANTIC_WEIGHTS: Dict[int, float] = {
    1: 0.35,   # Microstructure & wave physics dominate 1m horizon
    10: 0.85,  # Tactical intraday swing momentum
    30: 1.15,  # Intermediate structural trend
    60: 1.50,  # Macro narrative & regime persistence dominate 1h horizon
}

HORIZON_KEYS: Tuple[Tuple[str, str, int, float], ...] = (
    ("1m", "forward_1m", 1, 0.70),
    ("10m", "forward_10m", 10, 0.72),
    ("30m", "forward_30m", 30, 0.75),
    ("1h", "forward_1h", 60, 0.78),
)


@dataclass(frozen=True)
class JevCTConfig:
    """
    Hyperparameters for Coherence-Tempered Jev-Bayes (Jev-CT, MDPI Mathematics r1).
    Defaults follow Section 9.1 / Table 4 of Jev-Bayes_MDPI_Mathematics_preview_r1.pdf.
    """
    alpha_coh: float = 2.0        # Sensitivity to Noul coherence defect delta(x_t)
    beta_js: float = 5.0          # Sensitivity to cross-primitive JS discrepancy Delta_JS(x_t)
    tikhonov_eta: float = 0.01    # Tikhonov floor eta (Sec. 4.3, Prop. 2)
    evidence_cap_b: float = 3.0   # Symmetric log-evidence cap b (Sec. 6.1 Eq. 20, Thm. 4(ii))
    bridge_m0: float = 5.0        # Ordinal-to-Beta maximal pseudo-sample size m0 (Appendix A, Prop. 9)
    bregman_tol: float = 1e-12    # Safeguarded Newton-Bisection solver tolerance (Cor. 1)
    ood_tv_alert_threshold: float = 0.35  # Guardrail alert threshold for Theorem 4 TV bound
    use_score_kappa: bool = True  # Apply MAD confidence kappa_MAD(s_meta) in Eq. 19


def get_typesafe_api_key() -> str:
    return os.getenv("TYPESAFE_API_KEY", "").strip()

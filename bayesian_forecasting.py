"""
Backward-compatible facade re-exporting the Jev-Bayes (MDPI Mathematics r1) engine
from `src.jev_radar.jev_bayes`.
"""

import sys
from pathlib import Path

_SRC_DIR = str((Path(__file__).parent / "src").resolve())
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from jev_radar.jev_bayes import (  # noqa: F401, E402
    logit,
    sigmoid,
    compute_mad_confidence,
    estimate_training_prior_matching,
    compute_bregman_bernoulli_divergence,
    odds_space_bregman_projection,
    odds_space_i_projection,
    compute_js_divergence,
    deconvolve_pseudo_likelihood,
    compute_coherence_tempered_rate,
    compute_reactive_bias_range_B_bar,
    jev_ct_update,
    jev_safebayes_update,
    select_r_safebayes_rate,
    compute_calibration_error_bound,
    check_concentration_drift_condition,
    ordinal_to_beta_bridge,
    classify_bayes_factor_jeffreys,
    compute_beta_credible_interval,
    compute_epistemic_entropy_bits,
    compute_bayesian_horizon_forecast,
    compute_multi_horizon_bayesian_forecast,
)

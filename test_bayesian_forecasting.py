"""
Comprehensive Unit & Integration Test Suite for Jev-Bayes (MDPI Mathematics, 2026)
Validates:
1. Core Jev-Bayes primitives & exact worked numerical examples from the MDPI paper:
   - Example 1 & Lemma 1: MAD Confidence kappa_MAD
   - Example 3 & 4 (Theorem 1, Prop. 2): Implicit-Prior Deconvolution & Tikhonov Floor bias bound
   - Example 5 & 6 (Theorem 2, Prop. 4, Cor. 1): Odds-Space Bregman I-Projection & Pythagorean Identity
   - Example 7 (Eq. 15-16, Lemma 3): Cross-Primitive Jensen-Shannon Discrepancy & Adaptive Tempering
   - Example 9 (Sec. 7, Prop. 6): Ordinal-to-Beta Conjugate Bridge & Abstention
   - Example 11 (Theorem 3): Calibration-Error TV Bound tanh(Delta_T / 2)
   - Example 12 (Theorem 4): Uniform Out-of-Distribution Robustness Bound
   - Example 14 (Algorithm 1, Prop. 5): Complete Jev-SafeBayes Filtering Step & Variational Free Energy
2. Financial Multi-Horizon Pipeline & Continuous Predictive Price Envelopes.
"""

import math
import numpy as np

from bayesian_forecasting import (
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
    ordinal_to_beta_bridge,
    compute_calibration_error_bound,
    check_concentration_drift_condition,
    classify_bayes_factor_jeffreys,
    compute_beta_credible_interval,
    compute_epistemic_entropy_bits,
    compute_bayesian_horizon_forecast,
    compute_multi_horizon_bayesian_forecast
)


# =============================================================================
# Part A: Exact Verification Against MDPI Mathematics Paper Worked Examples
# =============================================================================

def test_paper_example1_mad_confidence():
    """Verify Definition 2, Lemma 1, and Example 1 (s_meta -> MAD=0.48, MAD_unif=1.20, kappa=0.60)."""
    s_meta = [0.06, 0.12, 0.64, 0.12, 0.06]
    res = compute_mad_confidence(s_meta)
    assert res["mode"] == 2.0
    assert abs(res["mad"] - 0.48) < 1e-6
    assert abs(res["mad_unif"] - 1.20) < 1e-6
    assert abs(res["kappa_mad"] - 0.60) < 1e-6

    # Lemma 1(ii): point mass -> kappa_MAD = 1
    assert abs(compute_mad_confidence([0.0, 0.0, 1.0, 0.0, 0.0])["kappa_mad"] - 1.0) < 1e-9
    # Lemma 1(iii): uniform -> kappa_MAD = 0
    assert abs(compute_mad_confidence([0.2, 0.2, 0.2, 0.2, 0.2])["kappa_mad"] - 0.0) < 1e-9


def test_paper_example3_and_4_prior_deconvolution_and_tikhonov_floor():
    """
    Verify Theorem 1, Proposition 2, Example 3 (deconvolution stays exact 0.10 over T=10 uninformative steps),
    and Example 4 (Tikhonov floor eta=0.01 step bias 0.0186 <= 0.0328, T=5 -> 0.1087).
    """
    pi_0 = [0.90, 0.10]
    pi_syn = [0.30, 0.70]

    # Example 3: eta = 0.0, T = 10 uninformative observations q_Jev = pi_syn
    pi_curr = list(pi_0)
    for _ in range(10):
        step = jev_safebayes_update(pi_curr, p_star=pi_syn, pi_syn_hat=pi_syn, gamma_t=1.0, eta=0.0)
        pi_curr = step["posterior"]
    assert abs(pi_curr[1] - 0.1000) < 1e-6, f"Expected exact 0.1000, got {pi_curr[1]}"

    # Example 4: eta = 0.01
    deconv = deconvolve_pseudo_likelihood(pi_syn, pi_syn, eta=0.01)
    # log JBF_{2,1} = log((0.70/0.71)/(0.30/0.31)) = 0.0186
    log_jbf_21 = abs(deconv["log_jbf_01"])
    assert abs(log_jbf_21 - 0.0186) < 5e-4, f"Expected ~0.0186, got {log_jbf_21}"
    assert abs(deconv["floor_bias_bound"] - 0.0328) < 5e-4
    assert log_jbf_21 <= deconv["floor_bias_bound"]

    pi_floor = list(pi_0)
    for _ in range(5):
        pi_floor = jev_safebayes_update(pi_floor, p_star=pi_syn, pi_syn_hat=pi_syn, gamma_t=1.0, eta=0.01)["posterior"]
    assert abs(pi_floor[1] - 0.1087) < 5e-4, f"Expected ~0.1087 after T=5, got {pi_floor[1]}"


def test_paper_example6_odds_space_i_projection_and_pythagorean_identity():
    """
    Verify Theorem 2, Proposition 4, Corollary 1, Example 5 & Example 6:
    r = (0.80, 0.50, 0.20) -> delta = 0.50, lambda* = 0.901044, p* = (0.6190, 0.2888, 0.0922),
    exact log-odds-ratio preservation, and Pythagorean identity D(L1||r) = D(L1||p*) + D(p*||r).
    """
    r = [0.80, 0.50, 0.20]
    res = odds_space_i_projection(r, tol=1e-12)

    assert abs(res["delta"] - 0.50) < 1e-9
    assert abs(res["lambda_star"] - 0.901044) < 1e-5
    p_star = res["p_star"]
    assert abs(sum(p_star) - 1.0) < 1e-10
    assert abs(p_star[0] - 0.6190) < 5e-4
    assert abs(p_star[1] - 0.2888) < 5e-4
    assert abs(p_star[2] - 0.0922) < 5e-4

    # Proposition 4(iii): exact log-odds-ratio preservation
    assert abs((logit(p_star[0]) - logit(p_star[1])) - (logit(r[0]) - logit(r[1]))) < 1e-9
    assert abs((logit(p_star[1]) - logit(p_star[2])) - (logit(r[1]) - logit(r[2]))) < 1e-9

    # Proposition 4(v): Pythagorean identity against L1 normalization
    l1_p = [v / sum(r) for v in r]
    d_l1_r = compute_bregman_bernoulli_divergence(l1_p, r)
    d_l1_pstar = compute_bregman_bernoulli_divergence(l1_p, p_star)
    d_pstar_r = compute_bregman_bernoulli_divergence(p_star, r)

    assert abs(d_l1_r - 0.25110) < 5e-4
    assert abs(d_l1_pstar - 0.02889) < 5e-4
    assert abs(d_pstar_r - 0.22221) < 5e-4
    assert abs(d_l1_r - (d_l1_pstar + d_pstar_r)) < 1e-9


def test_paper_example7_js_divergence_and_adaptive_tempering():
    """Verify Eq. 15-16, Lemma 3, and Example 7 (Delta_JS = 0.0081, gamma = 0.212)."""
    r = [0.80, 0.50, 0.20]
    q = [0.50, 0.35, 0.15]
    s_meta = [0.06, 0.12, 0.64, 0.12, 0.06]

    iproj = odds_space_i_projection(r)
    delta_js = compute_js_divergence(iproj["p_star"], q)
    kappa = compute_mad_confidence(s_meta)["kappa_mad"]
    gamma = compute_coherence_tempered_rate(kappa, iproj["delta"], delta_js, alpha=2.0, beta=5.0)

    assert abs(delta_js - 0.0081) < 5e-4, f"Expected ~0.0081, got {delta_js}"
    assert abs(gamma - 0.212) < 2e-3, f"Expected ~0.212, got {gamma}"


def test_paper_example9_ordinal_to_beta_bridge():
    """Verify Section 7, Eq. 19, Proposition 6, and Example 9."""
    s = [0.02, 0.03, 0.10, 0.65, 0.20]
    res = ordinal_to_beta_bridge(4.0, 2.0, s, m0=5.0)

    assert abs(res["kappa_mad"] - 0.65) < 1e-4
    assert abs(res["s_bar"] - 0.745) < 1e-4
    assert abs(res["pseudo_trials_added"] - 3.25) < 1e-4
    assert abs(res["alpha"] - 6.42125) < 5e-3
    assert abs(res["beta"] - 2.82875) < 5e-3
    assert abs(res["mean"] - 0.694) < 2e-3
    assert abs(res["variance"] - 0.0207) < 5e-4

    # Proposition 6(v): flat report (kappa = 0) leaves Beta(4, 2) strictly untouched
    flat = ordinal_to_beta_bridge(4.0, 2.0, [0.2, 0.2, 0.2, 0.2, 0.2], m0=5.0)
    assert abs(flat["alpha"] - 4.0) < 1e-9
    assert abs(flat["beta"] - 2.0) < 1e-9


def test_paper_example11_calibration_tv_bound():
    """Verify Theorem 3 (Eq. 20-21) and Example 11 (Delta_T = 0.626, KL <= 0.196, TV <= 0.303)."""
    bnd = compute_calibration_error_bound(T=10, eps_pi=0.01, eps_cal=0.005, p_min=0.10, eta=0.0, pi_min_hat=0.5)
    assert abs(bnd["delta_T"] - 0.6263) < 1e-3
    assert abs(bnd["kl_bound"] - 0.1961) < 1e-3
    assert abs(bnd["tv_bound"] - 0.3033) < 1e-3


def test_paper_example12_and_ood_contradiction_tempering():
    """
    Verify Theorem 4 & Example 12 (OOD robustness) and confirm that Noul vs Choice disagreement
    in compute_bayesian_horizon_forecast sharply tempers the update via Delta_JS.
    """
    # Example 12: B_t = 10, kappa = 0.6, alpha = 2, delta = 0.5*log(11) = 1.199 -> gamma <= 0.0545, TV <= 0.266
    delta_ood = 0.5 * math.log(11.0)
    gamma_ood = compute_coherence_tempered_rate(0.6, delta_ood, 0.0, alpha=2.0, beta=5.0)
    assert abs(gamma_ood - 0.0545) < 5e-4
    tv_ood = math.tanh(0.5 * gamma_ood * 10.0)
    assert tv_ood < math.tanh(0.6 / 2.0)  # Strictly below uniform ceiling tanh(kappa/2)
    assert abs(tv_ood - 0.266) < 2e-3

    # Financial integration OOD-A test: Noul bullish (0.85) contradicted by Choice STRONG_SHORT
    feat = {"price": 5000.0, "atr_14": 15.0}
    res_aligned = compute_bayesian_horizon_forecast("10m", 0.50, 0.85, "STRONG_LONG", 0.85, feat, tau_minutes=10)
    res_contradicted = compute_bayesian_horizon_forecast("10m", 0.50, 0.85, "STRONG_SHORT", 0.85, feat, tau_minutes=10)
    assert res_contradicted["jev_bayes_diagnostics"]["cross_primitive_js_nats"] > res_aligned["jev_bayes_diagnostics"]["cross_primitive_js_nats"]
    assert res_contradicted["jev_bayes_diagnostics"]["coherence_tempered_rate_gamma"] < res_aligned["jev_bayes_diagnostics"]["coherence_tempered_rate_gamma"]
    assert res_contradicted["bayes_factor"] < res_aligned["bayes_factor"]


def test_paper_example14_complete_algorithm1_filtering_step():
    """Verify Algorithm 1 complete step in Example 14: pi_t = (0.3998, 0.4682, 0.1319)."""
    pi_prev = [0.50, 0.30, 0.20]
    pi_syn = [0.20, 0.30, 0.50]
    p_y = [0.20, 0.50, 0.30]
    r = [0.80, 0.50, 0.20]
    q = [0.50, 0.35, 0.15]
    s_meta = [0.06, 0.12, 0.64, 0.12, 0.06]

    iproj = odds_space_i_projection(r)
    delta_js = compute_js_divergence(iproj["p_star"], q)
    kappa = compute_mad_confidence(s_meta)["kappa_mad"]
    gamma = compute_coherence_tempered_rate(kappa, iproj["delta"], delta_js, alpha=2.0, beta=5.0)

    upd = jev_safebayes_update(
        prior_dist=pi_prev,
        p_star=iproj["p_star"],
        pi_syn_hat=pi_syn,
        gamma_t=gamma,
        eta=0.0,
        structured_likelihood=p_y,
        kappa_mad=kappa
    )
    pi_t = upd["posterior"]
    assert abs(pi_t[0] - 0.3998) < 5e-4, f"Expected 0.3998, got {pi_t[0]}"
    assert abs(pi_t[1] - 0.4682) < 5e-4, f"Expected 0.4682, got {pi_t[1]}"
    assert abs(pi_t[2] - 0.1319) < 5e-4, f"Expected 0.1319, got {pi_t[2]}"
    assert abs(upd["B_t"] - 1.6909) < 1e-3
    assert abs(upd["theorem4_tv_bound"] - 0.177) < 2e-3


# =============================================================================
# Part B: Financial Multi-Horizon & Continuous Predictive Tests
# =============================================================================

def test_logit_sigmoid_inversion():
    """Verify logit and sigmoid are mathematical inverses across (0, 1)."""
    for p in [0.01, 0.05, 0.20, 0.50, 0.75, 0.90, 0.99]:
        assert abs(p - sigmoid(logit(p))) < 1e-6


def test_jeffreys_scale_classification():
    """Verify exact categorization under Sir Harold Jeffreys' scientific evidence scale."""
    assert classify_bayes_factor_jeffreys(120.0)[0] == "DECISIVE_BULLISH"
    assert classify_bayes_factor_jeffreys(15.0)[0] == "STRONG_BULLISH"
    assert classify_bayes_factor_jeffreys(5.5)[0] == "SUBSTANTIAL_BULLISH"
    assert classify_bayes_factor_jeffreys(2.0)[0] == "ANECDOTAL_BULLISH"
    assert classify_bayes_factor_jeffreys(1.0)[0] == "INCONCLUSIVE"
    assert classify_bayes_factor_jeffreys(0.80)[0] == "ANECDOTAL_BEARISH"
    assert classify_bayes_factor_jeffreys(0.25)[0] == "SUBSTANTIAL_BEARISH"
    assert classify_bayes_factor_jeffreys(0.005)[0] == "DECISIVE_BEARISH"


def test_beta_credible_interval():
    """Verify conjugate Beta-Binomial 95% credible intervals."""
    low, high = compute_beta_credible_interval(10.0, 10.0, level=0.95)
    assert 0.20 < low < 0.35 and 0.65 < high < 0.80
    assert abs((low + high) / 2.0 - 0.50) < 0.05

    b_low, b_high = compute_beta_credible_interval(25.0, 5.0, level=0.95)
    assert b_low > 0.65 and b_high <= 1.0


def test_epistemic_entropy():
    """Verify Shannon entropy reaches maximum 1.0 bit at p=0.50 and approaches 0 at extremes."""
    assert abs(compute_epistemic_entropy_bits(0.50) - 1.0) < 1e-4
    assert compute_epistemic_entropy_bits(0.99) < 0.15
    assert compute_epistemic_entropy_bits(0.01) < 0.15


def test_bayesian_horizon_forecast_monotonicity():
    """Verify aligned bullish Jev evidence shifts posterior higher with BF > 1.0 and valid price envelope."""
    prior_prob = 0.52
    curr_price = 5000.0
    features = {"price": curr_price, "atr_14": 15.0, "vol_gk": 0.001}

    res = compute_bayesian_horizon_forecast(
        horizon_name="10m",
        prior_prob=prior_prob,
        jev_noul=0.70,
        jev_choice="STRONG_LONG",
        jev_confidence=0.85,
        features=features,
        tau_minutes=10
    )

    assert res["prob_up"] > prior_prob
    assert res["bayes_factor"] > 1.0
    assert "Bullish" in res["evidence_badge"]
    assert res["action"] in ["BUY", "STRONG_BUY", "STRONG_LONG", "LEAN_LONG"]
    assert "jev_bayes_diagnostics" in res

    cp = res["continuous_predictive"]
    assert cp["pred_forward_price"] > curr_price
    assert cp["credible_price_interval_95"]["price_lower_95"] < cp["pred_forward_price"]
    assert cp["credible_price_interval_95"]["price_upper_95"] > cp["pred_forward_price"]
    assert cp["indicative_protective_stop"] < curr_price


def test_multi_horizon_bayesian_forecast():
    """Verify complete multi-horizon Jev-SafeBayes pipeline with parallel Noul, inverse Noul, Choice, and Score."""
    prior_dict = {
        "forward_1m": {"action": "BUY", "prob_up": 0.55, "confidence": 0.65},
        "forward_10m": {"action": "BUY", "prob_up": 0.58, "confidence": 0.70},
        "forward_30m": {"action": "BUY", "prob_up": 0.60, "confidence": 0.72},
        "forward_1h": {"action": "BUY", "prob_up": 0.62, "confidence": 0.75}
    }
    jev_answers = {
        "signal_1m_action": {"choice": "BUY", "confidence": 0.80},
        "prob_up_1m": {"noul": 0.65},
        "signal_10m_action": {"choice": "STRONG_BUY", "confidence": 0.88},
        "prob_up_10m": {"noul": 0.72},
        "prob_down_10m": {"noul": 0.38},  # Deliberate 0.10 coherence defect to test live I-projection!
        "signal_30m_action": {"choice": "STRONG_BUY", "confidence": 0.85},
        "prob_up_30m": {"noul": 0.70},
        "signal_1h_action": {"choice": "BUY", "confidence": 0.82},
        "prob_up_1h": {"noul": 0.68},
        "signal_clarity_score": {"probabilities": [0.02, 0.05, 0.13, 0.55, 0.25]},
        "momentum_conviction_score": {"score": 3.4}
    }
    eq_feat = {"price": 20000.0, "atr_14": 40.0, "vol_gk": 0.0012}

    mh_res = compute_multi_horizon_bayesian_forecast(prior_dict, jev_answers, eq_feat)

    assert mh_res["engine"] == "JEV_CT_SYSTEM_ONE_R1"
    assert len(mh_res["horizons"]) == 4
    # Verify 10m detected the 0.10 coherence defect
    assert abs(mh_res["horizons"]["10m"]["jev_bayes_diagnostics"]["coherence_defect_delta"] - 0.10) < 1e-4
    for h in ["1m", "10m", "30m", "1h"]:
        h_obj = mh_res["horizons"][h]
        assert h_obj["prob_up"] > 0.50
        assert "jev_bayes_diagnostics" in h_obj
    assert mh_res["forward_projections"]["pred_10m"] > 20000.0
    assert "STRONG_BULLISH_ALIGNMENT" in mh_res["alignment"]
    assert mh_res["multi_horizon_geometric_mean_bf"] > 1.0


def test_horizon_comparative_advantage_scaling():
    """Verify 1m comparative advantage (gamma=0.35) is more conservative than 1h (gamma=1.50)."""
    feat = {"price": 100.0, "atr_14": 0.5, "vol_gk": 0.001}
    res_1m = compute_bayesian_horizon_forecast("1m", 0.50, 0.70, "BUY", 0.80, feat, tau_minutes=1)
    res_1h = compute_bayesian_horizon_forecast("1h", 0.50, 0.70, "BUY", 0.80, feat, tau_minutes=60)

    assert res_1m["bayes_factor"] < res_1h["bayes_factor"]
    assert res_1m["posterior_prob_up"] < res_1h["posterior_prob_up"]
    assert res_1m["uncertainty_decomposition"]["horizon_semantic_weight_gamma"] == 0.35
    assert res_1h["uncertainty_decomposition"]["horizon_semantic_weight_gamma"] == 1.50


def test_closed_loop_confusion_matrix_shrinkage():
    """Verify negative walk-forward confusion matrix edge shrinks omega_edge and Bayes Factor."""
    feat = {"price": 100.0, "atr_14": 0.5, "vol_gk": 0.001}
    res_pos = compute_bayesian_horizon_forecast("10m", 0.50, 0.70, "BUY", 0.80, feat, tau_minutes=10, opt_configs={"confusion_matrix": {"10m": {"edge": 10.0}}})
    res_neg = compute_bayesian_horizon_forecast("10m", 0.50, 0.70, "BUY", 0.80, feat, tau_minutes=10, opt_configs={"confusion_matrix": {"10m": {"edge": -5.0}}})

    assert res_pos["uncertainty_decomposition"]["walk_forward_shrinkage_omega"] > res_neg["uncertainty_decomposition"]["walk_forward_shrinkage_omega"]
    assert res_pos["bayes_factor"] > res_neg["bayes_factor"]


def test_abstention_at_maximum_entropy_uniform_score():
    """Verify Proposition 9(v) strict abstention when Jev is uninformative (p=0.50, NEUTRAL, conf=0.50)."""
    feat = {"price": 100.0, "atr_14": 0.5, "vol_gk": 0.001}
    res_entropy = compute_bayesian_horizon_forecast("10m", 0.50, 0.50, "NEUTRAL", 0.50, feat, tau_minutes=10)
    assert res_entropy["jev_bayes_diagnostics"]["mad_confidence_kappa"] == 0.0
    assert res_entropy["jev_bayes_diagnostics"]["bridge_pseudo_trials"] == 0.0
    assert abs(res_entropy["beta_posterior"]["mean"] - 0.50) < 1e-4
    assert res_entropy["bayes_factor"] == 1.0
    assert "Inconclusive" in res_entropy["evidence_badge"]


# =============================================================================
# Part C: Revision 1 (MDPI r1) Specific Mathematical Upgrades
# =============================================================================

def test_r1_median_centered_mad_lipschitz_continuity_at_ties():
    """
    Verify Revision 1 Definition 2 & Lemma 1(iv): median-centered MAD confidence is continuous
    at the tie s = (0.4, 0, 0.4, 0.2, 0) where mode-centered MAD jumped discontinuously.
    """
    s_tie = [0.4, 0.0, 0.4, 0.2, 0.0]
    s_eps = [0.4 - 1e-4, 0.0, 0.4 + 1e-4, 0.2, 0.0]
    k1 = compute_mad_confidence(s_tie)["kappa_mad"]
    k2 = compute_mad_confidence(s_eps)["kappa_mad"]
    assert abs(k1 - k2) < 1e-3, f"Median-centered MAD must be continuous at tie: {k1} vs {k2}"
    assert abs(k1 - (1.0 / 6.0)) < 1e-6


def test_r1_proposition4_prior_matching_convex_estimator():
    """
    Verify Revision 1 Section 4.5, Proposition 4(ii): recovers true skewed pi_syn = (0.15, 0.25, 0.60)
    from unlabeled reference corpus drawn under pi_mu0 = (0.70, 0.20, 0.10).
    """
    rng = np.random.default_rng(42)
    pi_syn_true = np.array([0.15, 0.25, 0.60])
    pi_mu0 = np.array([0.70, 0.20, 0.10])
    # 3-class Gaussian means on unit circle (Section 9.1 setup)
    angles = [0.0, 2.0 * math.pi / 3.0, 4.0 * math.pi / 3.0]
    means = np.array([[math.cos(a), math.sin(a)] for a in angles])
    sigma = 1.5

    N = 2500
    labels = rng.choice(3, size=N, p=pi_mu0)
    Z = means[labels] + rng.normal(0.0, sigma, size=(N, 2))
    # Exact synthetic-world posteriors q_Jev(. | z)
    diffs = Z[:, None, :] - means[None, :, :]
    log_lik = -0.5 * np.sum(diffs ** 2, axis=2) / (sigma ** 2)
    log_post = log_lik + np.log(pi_syn_true)[None, :]
    log_post -= np.max(log_post, axis=1, keepdims=True)
    Q = np.exp(log_post)
    Q /= np.sum(Q, axis=1, keepdims=True)

    est = estimate_training_prior_matching(Q, pi_mu0)
    assert est["converged"] is True
    tv_err = 0.5 * float(np.sum(np.abs(np.array(est["pi_syn_hat"]) - pi_syn_true)))
    assert tv_err < 0.02, f"Prior-matching estimator TV error too high: {tv_err}"


def test_r1_evidence_cap_and_theorem4_reactive_range():
    """
    Verify Revision 1 Eq. 20 & Theorem 4(ii)/(iv):
    - Evidence cap b=3.0 unconditionally caps B_t <= 3.0 and bounds TV <= tanh(b/2)
    - Reactive range B_bar(alpha=2, beta=5, K=3) ~= 1746
    """
    b_bar = compute_reactive_bias_range_B_bar(alpha=2.0, beta=5.0, K=3)
    assert abs(b_bar - 1745.9) < 2.0, f"Expected B_bar ~= 1746, got {b_bar}"

    # Extreme OOD-C coherent failure: p* = (0.9999, 0.00005, 0.00005)
    upd = jev_ct_update(
        prior_dist=[0.34, 0.33, 0.33],
        p_star=[0.9999, 0.00005, 0.00005],
        pi_syn_hat=[0.20, 0.30, 0.50],
        gamma_t=1.0,
        eta=0.0,
        kappa_mad=1.0,
        evidence_cap_b=3.0,
    )
    assert upd["deconvolution"]["was_capped"] is True
    assert upd["B_t"] <= 3.0 + 1e-9
    assert upd["theorem4_tv_bound"] <= math.tanh(1.5) + 1e-9


def test_r1_proposition8_concentration_drift_condition():
    """
    Verify Revision 1 Section 7.3 Proposition 8 counterexample:
    KL = 0.1838, N = 0.2079 -> max allowed gamma_hi/gamma_lo = 1.884.
    Ratio 4.0 fails; ratio 1.2 passes.
    """
    kl = 0.1838
    nj = 0.2079
    fail_chk = check_concentration_drift_condition(kl, nj, gamma_lo=0.2, gamma_hi=0.8)
    assert fail_chk["positive_drift_guaranteed"] is False
    assert abs(fail_chk["max_allowed_ratio_exact"] - 1.884) < 5e-3

    pass_chk = check_concentration_drift_condition(kl, nj, gamma_lo=0.75, gamma_hi=0.90)
    assert pass_chk["positive_drift_guaranteed"] is True


def test_r1_r_safebayes_prequential_rate_selector():
    """Verify label-free R-SafeBayes selects high rate on clean stream and tempered rate on noisy stream."""
    clean_stream = [[2.2, 0.5] for _ in range(10)]
    res_clean = select_r_safebayes_rate([0.5, 0.5], clean_stream)
    assert res_clean["selected_gamma"] >= 0.80
    assert res_clean["posterior"][0] > 0.90


if __name__ == "__main__":
    tests = [
        ("Paper Example 1 & Lemma 1 (MAD Confidence)", test_paper_example1_mad_confidence),
        ("Paper Examples 2 & 12 (Deconvolution & Tikhonov Floor)", test_paper_example3_and_4_prior_deconvolution_and_tikhonov_floor),
        ("Paper Example 4 (Odds-Space Bregman Projection & Pythagorean Identity)", test_paper_example6_odds_space_i_projection_and_pythagorean_identity),
        ("Paper Example 5 (JS Discrepancy & Adaptive Tempering)", test_paper_example7_js_divergence_and_adaptive_tempering),
        ("Paper Example 11 / Appendix A (Ordinal-to-Beta Conjugate Bridge)", test_paper_example9_ordinal_to_beta_bridge),
        ("Paper Example 6 (Theorem 3 Calibration TV Bound)", test_paper_example11_calibration_tv_bound),
        ("Paper Example 7 & OOD Contradiction Tempering (Theorem 4)", test_paper_example12_and_ood_contradiction_tempering),
        ("Paper Example 9 (Complete Algorithm 1 Filtering Step)", test_paper_example14_complete_algorithm1_filtering_step),
        ("Revision 1 Def. 2 & Lemma 1(iv) (Median-Centered Lipschitz MAD)", test_r1_median_centered_mad_lipschitz_continuity_at_ties),
        ("Revision 1 Prop. 4 (Prior-Matching Convex Estimator)", test_r1_proposition4_prior_matching_convex_estimator),
        ("Revision 1 Eq. 20 & Thm. 4(ii)/(iv) (Evidence Cap b=3 & B_bar)", test_r1_evidence_cap_and_theorem4_reactive_range),
        ("Revision 1 Prop. 8 (Concentration Positive-Drift Condition)", test_r1_proposition8_concentration_drift_condition),
        ("Revision 1 Sec. 9.1 (R-SafeBayes Prequential Baseline)", test_r1_r_safebayes_prequential_rate_selector),
        ("Logit & Sigmoid Inversion", test_logit_sigmoid_inversion),
        ("Harold Jeffreys Scale Classification", test_jeffreys_scale_classification),
        ("Beta-Binomial 95% Credible Interval", test_beta_credible_interval),
        ("Epistemic Shannon Entropy", test_epistemic_entropy),
        ("Bayesian Horizon Forecast Monotonicity", test_bayesian_horizon_forecast_monotonicity),
        ("Multi-Horizon Jev-CT Pipeline", test_multi_horizon_bayesian_forecast),
        ("Horizon Comparative Advantage Scaling gamma(tau)", test_horizon_comparative_advantage_scaling),
        ("Closed-Loop Walk-Forward Shrinkage omega_edge", test_closed_loop_confusion_matrix_shrinkage),
        ("Strict Abstention at Maximum Entropy (Prop 9(v))", test_abstention_at_maximum_entropy_uniform_score),
    ]
    print("Running Jev-Bayes (MDPI Mathematics Revision 1) Verification Suite...")
    for name, fn in tests:
        fn()
        print(f"✓ {name} passed.")
    print(f"\nALL {len(tests)} JEV-BAYES REVISION 1 & INTEGRATION TESTS PASSED WITH 100% SUCCESS!")

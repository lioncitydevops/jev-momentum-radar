"""
Jev-Bayes (MDPI Mathematics, Revision 1 — `Jev-Bayes_MDPI_Mathematics_preview_r1.pdf`):
Prior-Deconvolved and Coherence-Tempered Bayesian Inference via Calibrated Discriminative Oracles.

Core Mathematical Components:
1. Median-Centered Lipschitz-Continuous MAD Confidence kappa_MAD (Sec. 3, Def. 2, Lemma 1(iv))
2. Implicit-Prior Deconvolution via Null-State Anchoring, Tikhonov Floor eta (Sec. 4.2-4.3, Thm. 1, Prop. 2),
   and Convex Consistent Prior-Matching Estimator from Reference Corpus (Sec. 4.5, Prop. 4, Eq. 11-12)
3. Odds-Space Bregman Projection of Parallel Noul Primitives (Sec. 5, Thm. 2, Prop. 5, Cor. 1)
   with Normalized Defect delta_bar = delta / (K - 1) (Remark 2) and Cross-Primitive JS Discrepancy (Eq. 18)
4. Coherence-Tempered Generalized Bayes (Jev-CT) with Evidence Cap b in (0, inf]
   (Sec. 6, Eq. 19-21, Lemma 3, Prop. 6, Algorithm 1) + R-SafeBayes Prequential Baseline (Sec. 9.1)
5. Theoretical Guarantees: Calibration Error TV Bound (Thm. 3, Prop. 7),
   One-Step OOD Influence Bound with Exact Reactive Range B_bar (Thm. 4(i)-(iv)),
   and Exponential Concentration Drift Check (Thm. 5, Prop. 8)
6. Appendix A: Ordinal-to-Beta Conjugate Bridge for Continuous Rates (Prop. 9, Eq. 32)
7. Financial Multi-Horizon Extension: Continuous Lognormal Predictive Price Envelopes,
   Orthogonal Aleatoric/Epistemic Uncertainty Decomposition, & Harold Jeffreys Evidence Scale.
"""

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np

from .config import HORIZON_SEMANTIC_WEIGHTS, HORIZON_KEYS, JevCTConfig

try:
    import scipy.stats as stats
    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False


# =============================================================================
# 1. Elementary Log-Odds & Numerical Utilities
# =============================================================================

def logit(p: float) -> float:
    """Computes natural log-odds: logit(p) = ln(p / (1 - p)). Clamped for numerical stability."""
    p_clamped = max(1e-7, min(1.0 - 1e-7, float(p)))
    return math.log(p_clamped / (1.0 - p_clamped))


def sigmoid(x: float) -> float:
    """Computes standard logistic sigmoid: sigma(x) = 1 / (1 + exp(-x))."""
    if x >= 40.0:
        return 1.0 - 1e-7
    if x <= -40.0:
        return 1e-7
    return 1.0 / (1.0 + math.exp(-x))


def _logsumexp(log_w: Sequence[float]) -> float:
    """Numerically stable LogSumExp(log_w)."""
    m = max(log_w)
    return m + math.log(sum(math.exp(v - m) for v in log_w))


# =============================================================================
# 2. Section 3 (Def. 2 & Lemma 1): Median-Centered Lipschitz MAD Confidence
# =============================================================================

def _weighted_median_index(s: np.ndarray) -> float:
    """
    Computes a median m* of discrete distribution s on {0, ..., n-1}, attaining
    min_{m in R} sum_{i=0}^{n-1} s_i |i - m|. Continuous in s (Revision 1 Lemma 1(iv)).
    """
    cum = np.cumsum(s)
    idx = int(np.searchsorted(cum, 0.5))
    return float(min(idx, len(s) - 1))


def compute_mad_confidence(score_dist: Sequence[float]) -> Dict[str, float]:
    """
    Computes median-centered MAD confidence kappa_MAD(s) on {0, ..., n-1}
    (Revision 1 Definition 2, Eq. 2, Lemma 1(i)-(iv)):
        MAD(s) = min_{m in R} sum_{i=0}^{n-1} s_i |i - m|
        MAD_unif = MAD(u) for uniform u on {0, ..., n-1}
        kappa_MAD(s) = max(0, 1 - MAD(s) / MAD_unif) in [0, 1]
    Lipschitz continuous on Delta^{n-1} with constant (n - 1) / MAD_unif.
    """
    s = np.asarray(score_dist, dtype=float)
    n = len(s)
    if n < 2:
        return {"kappa_mad": 1.0, "mad": 0.0, "mad_unif": 0.0, "median": 0.0, "mode": 0.0, "mean": 0.0, "s_bar": 0.5}

    s = np.clip(s, 0.0, None)
    total = float(np.sum(s))
    s = np.full(n, 1.0 / n) if total <= 0 else (s / total)

    indices = np.arange(n, dtype=float)
    median_idx = _weighted_median_index(s)
    mad_s = float(np.sum(s * np.abs(indices - median_idx)))

    # Uniform MAD about its median
    u = np.full(n, 1.0 / n)
    median_unif = _weighted_median_index(u)
    mad_unif = float(np.sum(u * np.abs(indices - median_unif)))

    kappa = max(0.0, min(1.0, 1.0 - (mad_s / mad_unif))) if mad_unif > 0 else 1.0
    mean_s = float(np.sum(indices * s))
    s_bar = mean_s / float(n - 1)

    max_val = float(np.max(s))
    argmax_indices = [i for i in range(n) if abs(s[i] - max_val) <= 1e-12]
    mode_idx = float(argmax_indices[(len(argmax_indices) - 1) // 2])

    return {
        "kappa_mad": float(kappa),
        "mad": float(mad_s),
        "mad_unif": float(mad_unif),
        "median": float(median_idx),
        "mode": mode_idx,
        "mean": float(mean_s),
        "s_bar": float(s_bar),
    }


def _synthesize_score_distribution(
    confidence: float,
    conviction_score: Optional[float] = None,
    n_levels: int = 5,
) -> List[float]:
    """
    Synthesizes a calibrated ordinal clarity/familiarity Score rubric s_meta in Delta^{n-1}
    when only scalar confidence is provided (e.g. offline prior fallback).
    At confidence=0.50 -> exact uniform distribution -> kappa_MAD = 0.0 (abstention).
    """
    c = float(np.clip(confidence, 0.50, 0.99))
    sharpness = (c - 0.50) / 0.49
    if conviction_score is not None:
        conv_factor = min(1.0, abs(float(conviction_score)) / 100.0)
        sharpness = float(np.clip(0.80 * sharpness + 0.20 * conv_factor, 0.0, 1.0))

    if sharpness <= 1e-6:
        return [1.0 / n_levels] * n_levels

    center = min(float(n_levels - 1), 2.0 + 1.5 * sharpness)
    beta_temp = 5.5 * (sharpness ** 1.35)
    raw = [math.exp(-beta_temp * abs(i - center)) for i in range(n_levels)]
    z = sum(raw)
    return [v / z for v in raw]


# =============================================================================
# 3. Section 4.5 (Prop. 4, Eq. 11-12): Convex Prior-Matching Anchor Estimator
# =============================================================================

def estimate_training_prior_matching(
    q_corpus: Sequence[Sequence[float]],
    pi_mu0: Sequence[float],
    max_iter: int = 500,
    tol: float = 1e-10,
) -> Dict[str, Any]:
    """
    Recovers the oracle's implicit training prior pi_syn from an unlabeled reference corpus
    with known class frequencies pi_mu0 via the convex consistent Prior-Matching Estimator
    (Revision 1 Section 4.5, Proposition 4(ii), Eq. 11-12):
        G_N(u) = (1/N) sum_{j=1}^N log(sum_k q_k(x_j) exp(u_k)) - sum_k pi_mu0(theta_k) u_k
        pi_syn_hat(theta_k) proportional to pi_mu0(theta_k) * exp(-u_hat_k)

    Solved via the MLLS/EM fixed-point iteration for the source prior (guaranteed global optimum
    by convexity of G_N on 1^perp).
    """
    Q = np.asarray(q_corpus, dtype=float)
    if Q.ndim != 2 or Q.shape[0] == 0:
        raise ValueError("q_corpus must be a non-empty 2D array of shape (N, K).")
    N, K = Q.shape
    Q = np.clip(Q, 1e-12, 1.0)
    Q = Q / np.sum(Q, axis=1, keepdims=True)

    target = np.asarray(pi_mu0, dtype=float)
    target = np.clip(target, 1e-12, 1.0)
    target = target / float(np.sum(target))

    # Fixed-point iteration: find pi_syn s.t. mean_j [ q_j * (target / pi_syn) / Z_j ] == target
    pi_syn = np.full(K, 1.0 / K, dtype=float)
    converged = False
    iters = 0

    for it in range(1, max_iter + 1):
        iters = it
        ratios = target / np.clip(pi_syn, 1e-12, None)
        weighted = Q * ratios[None, :]
        denom = np.sum(weighted, axis=1, keepdims=True)
        tilted = weighted / np.clip(denom, 1e-12, None)
        avg_tilted = np.mean(tilted, axis=0)

        # Multiplicative update derived from stationarity of G_N(u)
        pi_next = pi_syn * (avg_tilted / np.clip(target, 1e-12, None))
        pi_next = np.clip(pi_next, 1e-12, None)
        pi_next = pi_next / float(np.sum(pi_next))

        if float(np.max(np.abs(pi_next - pi_syn))) <= tol:
            pi_syn = pi_next
            converged = True
            break
        pi_syn = pi_next

    u_hat = np.log(target / np.clip(pi_syn, 1e-12, None))
    # Evaluate convex objective G_N(u_hat)
    g_val = float(np.mean(np.log(np.sum(Q * np.exp(u_hat)[None, :], axis=1))) - np.sum(target * u_hat))

    return {
        "pi_syn_hat": [float(v) for v in pi_syn],
        "u_hat": [float(v) for v in u_hat],
        "objective_G_N": g_val,
        "iterations": iters,
        "converged": converged,
        "corpus_size": N,
    }


# =============================================================================
# 4. Section 5 (Thm. 2, Prop. 5, Cor. 1): Odds-Space Bregman Projection
# =============================================================================

def compute_bregman_bernoulli_divergence(p: Sequence[float], r: Sequence[float]) -> float:
    """
    Composite Bernoulli Kullback-Leibler (Bregman) divergence (Eq. 14, Lemma 2):
        D(p || r) = sum_k [ p_k log(p_k / r_k) + (1 - p_k) log((1 - p_k) / (1 - r_k)) ]
    """
    eps = 1e-12
    total = 0.0
    for pk, rk in zip(p, r):
        pk_c = max(eps, min(1.0 - eps, float(pk)))
        rk_c = max(eps, min(1.0 - eps, float(rk)))
        total += pk_c * math.log(pk_c / rk_c) + (1.0 - pk_c) * math.log((1.0 - pk_c) / (1.0 - rk_c))
    return float(total)


def odds_space_bregman_projection(
    r: Sequence[float],
    tol: float = 1e-12,
    max_iter: int = 100,
) -> Dict[str, Any]:
    """
    Projects parallel binary Noul marginals r in (0, 1)^K onto the probability simplex Delta^{K-1}
    under the composite Bernoulli Bregman divergence (Theorem 2, Proposition 5, Corollary 1):
        p*_k = sigma(logit(r_k) - lambda*)
    where lambda* is the unique root of g(lambda) = sum_k sigma(logit(r_k) - lambda) - 1 = 0
    on [min_k l_k - logit(1/K), max_k l_k - logit(1/K)].

    Also returns normalized coherence defect delta_bar = delta / (K - 1) (Revision 1 Remark 2).
    """
    eps = 1e-9
    r_arr = [max(eps, min(1.0 - eps, float(v))) for v in r]
    K = len(r_arr)
    if K < 2:
        return {
            "p_star": [1.0] if K == 1 else [],
            "lambda_star": 0.0,
            "delta": abs(1.0 - sum(r_arr)),
            "delta_normalized": 0.0,
            "bregman_divergence": 0.0,
            "iterations": 0,
        }

    delta = abs(1.0 - sum(r_arr))
    delta_norm = delta / float(K - 1)
    ell = [math.log(v / (1.0 - v)) for v in r_arr]

    if delta <= tol:
        return {
            "p_star": list(r_arr),
            "lambda_star": 0.0,
            "delta": float(delta),
            "delta_normalized": float(delta_norm),
            "bregman_divergence": 0.0,
            "iterations": 0,
        }

    logit_inv_k = math.log((1.0 / K) / (1.0 - 1.0 / K))
    lam_lo = min(ell) - logit_inv_k
    lam_hi = max(ell) - logit_inv_k

    # Corollary 1 edge case: W == 0 (all Noul outputs equal) -> exact single-point bracket
    if abs(lam_hi - lam_lo) <= tol:
        lam = lam_lo
        p_star = [1.0 / K] * K
        return {
            "p_star": p_star,
            "lambda_star": float(lam),
            "delta": float(delta),
            "delta_normalized": float(delta_norm),
            "bregman_divergence": compute_bregman_bernoulli_divergence(p_star, r_arr),
            "iterations": 0,
        }

    def _eval_g(lam_v: float) -> Tuple[float, float, List[float]]:
        probs = [sigmoid(lk - lam_v) for lk in ell]
        g_val = sum(probs) - 1.0
        g_prime = -sum(pk * (1.0 - pk) for pk in probs)
        return g_val, g_prime, probs

    lam = 0.5 * (lam_lo + lam_hi)
    p_star = [1.0 / K] * K
    iters = 0

    for it in range(1, max_iter + 1):
        iters = it
        g_val, g_prime, p_star = _eval_g(lam)
        if abs(g_val) <= tol or abs(lam_hi - lam_lo) <= tol:
            break

        if g_val > 0.0:
            lam_lo = lam
        else:
            lam_hi = lam

        if g_prime < -1e-15:
            lam_newton = lam - g_val / g_prime
            lam = lam_newton if (lam_lo < lam_newton < lam_hi) else (0.5 * (lam_lo + lam_hi))
        else:
            lam = 0.5 * (lam_lo + lam_hi)

    _, _, p_star = _eval_g(lam)
    s_p = sum(p_star)
    if s_p > 0:
        p_star = [pk / s_p for pk in p_star]

    return {
        "p_star": p_star,
        "lambda_star": float(lam),
        "delta": float(delta),
        "delta_normalized": float(delta_norm),
        "bregman_divergence": compute_bregman_bernoulli_divergence(p_star, r_arr),
        "iterations": iters,
    }


# Backward-compatible alias for earlier code/tests
odds_space_i_projection = odds_space_bregman_projection


def compute_js_divergence(p: Sequence[float], q: Sequence[float]) -> float:
    """
    Jensen-Shannon divergence JS(p || q) in natural log units (nats), bounded in [0, ln 2] (Eq. 18).
    """
    eps = 1e-12
    p_arr = np.clip(np.asarray(p, dtype=float), eps, None)
    q_arr = np.clip(np.asarray(q, dtype=float), eps, None)
    p_arr = p_arr / np.sum(p_arr)
    q_arr = q_arr / np.sum(q_arr)

    m = 0.5 * (p_arr + q_arr)
    kl_pm = float(np.sum(p_arr * np.log(p_arr / m)))
    kl_qm = float(np.sum(q_arr * np.log(q_arr / m)))
    return float(max(0.0, 0.5 * (kl_pm + kl_qm)))


# =============================================================================
# 5. Section 4 & 6: Implicit-Prior Deconvolution & Jev-CT Capped Gibbs Update
# =============================================================================

def deconvolve_pseudo_likelihood(
    p_star: Sequence[float],
    pi_syn_hat: Sequence[float],
    eta: float = 0.01,
    evidence_cap_b: Optional[float] = None,
) -> Dict[str, Any]:
    """
    Prior-deconvolved pseudo-likelihood with Tikhonov floor eta >= 0 and optional
    symmetric log-evidence cap b in (0, inf] (Sec. 4.2-4.3 Eq. 7, Sec. 6.1 Eq. 20, Prop. 2):
        L_tilde_Jev(theta_k; x) = p*_k(x) / (pi_syn_hat(theta_k) + eta)
        ell_k^b(x) = clip_{[-b, b]}(log L_tilde_Jev(theta_k; x))
    """
    eps = 1e-12
    p_vec = [max(eps, float(v)) for v in p_star]
    pi_vec = [max(eps, float(v)) for v in pi_syn_hat]
    eta_val = max(0.0, float(eta))

    l_tilde = [pk / (pik + eta_val) for pk, pik in zip(p_vec, pi_vec)]
    log_l_raw = [math.log(max(eps, lv)) for lv in l_tilde]

    if evidence_cap_b is not None and math.isfinite(evidence_cap_b) and evidence_cap_b > 0:
        b = float(evidence_cap_b)
        log_l_capped = [max(-b, min(b, lv)) for lv in log_l_raw]
        was_capped = any(abs(lv) > b for lv in log_l_raw)
    else:
        log_l_capped = list(log_l_raw)
        was_capped = False

    jbf_01 = math.exp(log_l_capped[0] - log_l_capped[1]) if len(log_l_capped) >= 2 else 1.0
    b_t = max(abs(v) for v in log_l_capped)
    pi_min = min(pi_vec)
    floor_bias_bound = math.log(1.0 + eta_val / pi_min) if pi_min > 0 else 0.0

    return {
        "l_tilde": l_tilde,
        "log_l_tilde": log_l_capped,
        "log_l_raw": log_l_raw,
        "was_capped": was_capped,
        "evidence_cap_b": evidence_cap_b,
        "jbf_01": float(jbf_01),
        "log_jbf_01": float(log_l_capped[0] - log_l_capped[1]) if len(log_l_capped) >= 2 else 0.0,
        "B_t": float(b_t),
        "floor_bias_bound": float(floor_bias_bound),
        "eta": eta_val,
    }


def compute_coherence_tempered_rate(
    kappa_mad: float,
    delta: float,
    delta_js: float,
    alpha: float = 2.0,
    beta: float = 5.0,
) -> float:
    """
    Jev-CT adaptive observation-dependent learning rate (Revision 1 Sec. 6.1, Eq. 19, Lemma 3):
        gamma(x_t) = kappa_MAD(s_meta(x_t)) * exp(-alpha * delta(x_t) - beta * Delta_JS(x_t))
    Paper defaults: (alpha, beta) = (2.0, 5.0).
    """
    kappa = float(np.clip(kappa_mad, 0.0, 1.0))
    d = max(0.0, float(delta))
    js = max(0.0, float(delta_js))
    return float(np.clip(kappa * math.exp(-float(alpha) * d - float(beta) * js), 0.0, 1.0))


def compute_reactive_bias_range_B_bar(alpha: float, beta: float, K: int) -> float:
    """
    Theorem 4(iv) exact upper range of OOD biases over which reactive diagnostics can apply:
        B_bar(alpha, beta, K) = exp(alpha * (K - 1) + beta * ln(2)) - 1
    """
    return float(math.exp(float(alpha) * max(1, K - 1) + float(beta) * math.log(2.0)) - 1.0)


def jev_ct_update(
    prior_dist: Sequence[float],
    p_star: Sequence[float],
    pi_syn_hat: Sequence[float],
    gamma_t: float,
    eta: float = 0.01,
    structured_likelihood: Optional[Sequence[float]] = None,
    kappa_mad: Optional[float] = None,
    evidence_cap_b: Optional[float] = None,
    alpha_coh: float = 2.0,
    beta_js: float = 5.0,
) -> Dict[str, Any]:
    """
    Executes one complete Algorithm 1 Jev-CT filtering step (Revision 1 Eq. 20-21, Prop. 6, Thm. 4):
        ell_k^b = clip_{[-b, b]}(log(p*_k / (pi_syn_hat_k + eta)))
        log w_k = log pi_{t-1}(theta_k) + log p(y_t | theta_k) + gamma_t * ell_k^b
        pi_t = exp(log w - LogSumExp(log w))
    """
    eps = 1e-12
    K = len(prior_dist)
    prior_arr = [max(eps, float(v)) for v in prior_dist]
    s_pr = sum(prior_arr)
    prior_arr = [v / s_pr for v in prior_arr]

    deconv = deconvolve_pseudo_likelihood(p_star, pi_syn_hat, eta=eta, evidence_cap_b=evidence_cap_b)
    log_l = deconv["log_l_tilde"]
    b_t = deconv["B_t"]

    log_py = [math.log(max(eps, float(v))) for v in structured_likelihood] if structured_likelihood is not None else [0.0] * K
    log_w = [math.log(prior_arr[k]) + log_py[k] + float(gamma_t) * log_l[k] for k in range(K)]
    log_z = _logsumexp(log_w)
    posterior = [math.exp(lw - log_z) for lw in log_w]

    gamma_abs = max(0.0, float(gamma_t))
    tv_bound_step = math.tanh(0.5 * gamma_abs * b_t)
    kl_bound_step = 0.5 * ((gamma_abs * b_t) ** 2)
    kappa_eff = float(np.clip(kappa_mad, 0.0, 1.0)) if kappa_mad is not None else min(1.0, gamma_abs)
    uniform_tv_ceiling = math.tanh(0.5 * kappa_eff)
    capped_tv_bound = math.tanh(0.5 * kappa_eff * float(evidence_cap_b)) if (evidence_cap_b and math.isfinite(evidence_cap_b)) else None
    b_bar = compute_reactive_bias_range_B_bar(alpha_coh, beta_js, K)

    return {
        "posterior": posterior,
        "log_z": float(log_z),
        "variational_objective": float(-log_z),
        "deconvolution": deconv,
        "gamma_t": float(gamma_t),
        "B_t": float(b_t),
        "theorem4_tv_bound": float(tv_bound_step),
        "theorem4_kl_bound": float(kl_bound_step),
        "theorem4_uniform_tv_ceiling": float(uniform_tv_ceiling),
        "theorem4_capped_tv_bound": float(capped_tv_bound) if capped_tv_bound is not None else None,
        "theorem4_reactive_B_bar": float(b_bar),
    }


# Backward-compatible alias
jev_safebayes_update = jev_ct_update


def select_r_safebayes_rate(
    prior_dist: Sequence[float],
    l_tilde_stream: Sequence[Sequence[float]],
    candidate_rates: Optional[Sequence[float]] = None,
) -> Dict[str, Any]:
    """
    Label-free Randomized SafeBayes (R-SafeBayes) global rate selector (Revision 1 Section 9.1):
    Selects gamma in {0.05, 0.10, ..., 1.0} minimizing prequential randomized log-loss:
        sum_t E_{theta ~ pi_{t-1}^gamma} [ -log L_tilde_Jev(theta; x_t) ]
    Useful as an unsupervised global fallback benchmark under coherent shared failure (OOD-C).
    """
    rates = list(candidate_rates) if candidate_rates is not None else [round(0.05 * i, 2) for i in range(1, 21)]
    eps = 1e-12
    best_gamma = 1.0
    best_loss = float("inf")
    best_post = list(prior_dist)

    for g in rates:
        pi = np.clip(np.asarray(prior_dist, dtype=float), eps, None)
        pi = pi / np.sum(pi)
        total_loss = 0.0
        for l_vec in l_tilde_stream:
            lv = np.clip(np.asarray(l_vec, dtype=float), eps, None)
            log_lv = np.log(lv)
            total_loss += float(np.sum(pi * (-log_lv)))
            log_w = np.log(np.clip(pi, eps, None)) + g * log_lv
            log_w = log_w - np.max(log_w)
            w = np.exp(log_w)
            pi = w / np.sum(w)
        if total_loss < best_loss:
            best_loss = total_loss
            best_gamma = g
            best_post = [float(v) for v in pi]

    return {
        "selected_gamma": float(best_gamma),
        "prequential_loss": float(best_loss),
        "posterior": best_post,
    }


# =============================================================================
# 6. Section 7 (Thm. 3 & Prop. 8) & Appendix A (Prop. 9):
#    Theoretical Guarantees & Ordinal-to-Beta Conjugate Bridge
# =============================================================================

def compute_calibration_error_bound(
    T: int,
    eps_pi: float,
    eps_cal: float,
    p_min: float,
    eta: float = 0.0,
    pi_min_hat: float = 0.5,
) -> Dict[str, float]:
    """
    Finite-sample calibration-error posterior bound (Theorem 3, Eq. 22-23):
        Delta_T = T * (eps_pi + eps_cal / (p_min - eps_cal) + log(1 + eta / pi_min_hat))
        D_KL(pi*_T || pi_tilde_T) <= Delta_T^2 / 2,  ||pi*_T - pi_tilde_T||_TV <= tanh(Delta_T / 2)
    """
    denom = max(1e-9, float(p_min) - float(eps_cal))
    floor_term = math.log(1.0 + max(0.0, float(eta)) / max(1e-9, float(pi_min_hat)))
    delta_t = float(T) * (float(eps_pi) + float(eps_cal) / denom + floor_term)
    return {
        "delta_T": float(delta_t),
        "kl_bound": float(0.5 * (delta_t ** 2)),
        "tv_bound": float(math.tanh(0.5 * delta_t)),
    }


def check_concentration_drift_condition(
    kl_j: float,
    n_j: float,
    gamma_lo: float,
    gamma_hi: float,
    eps_bar: float = 0.0,
) -> Dict[str, Any]:
    """
    Checkable sufficient condition for positive drift in exponential posterior concentration
    (Revision 1 Section 7.3, Proposition 8, Eq. 31):
        E[D_t^(j) | F_{t-1}] >= gamma_lo * KL_j - (gamma_hi - gamma_lo) * N_j - 2 * gamma_hi * eps_bar
    When eps_bar == 0, holds iff gamma_hi / gamma_lo < 1 + KL_j / N_j.
    """
    mu_lb = float(gamma_lo) * float(kl_j) - (float(gamma_hi) - float(gamma_lo)) * float(n_j) - 2.0 * float(gamma_hi) * float(eps_bar)
    ratio = float(gamma_hi) / max(1e-12, float(gamma_lo))
    max_allowed_ratio = 1.0 + (float(kl_j) / max(1e-12, float(n_j)))
    return {
        "mu_lower_bound": float(mu_lb),
        "positive_drift_guaranteed": bool(mu_lb > 0.0),
        "gamma_ratio": float(ratio),
        "max_allowed_ratio_exact": float(max_allowed_ratio),
    }


def ordinal_to_beta_bridge(
    a_prev: float,
    b_prev: float,
    score_dist: Sequence[float],
    m0: float = 5.0,
) -> Dict[str, float]:
    """
    Ordinal-to-Beta conjugate bridge for continuous rates (Revision 1 Appendix A, Prop. 9, Eq. 32):
        a_t = a_{t-1} + m_0 * kappa_t * s_bar_t
        b_t = b_{t-1} + m_0 * kappa_t * (1 - s_bar_t)
    """
    mad_info = compute_mad_confidence(score_dist)
    kappa_t = mad_info["kappa_mad"]
    s_bar_t = mad_info["s_bar"]

    pseudo_trials = float(m0) * kappa_t
    a_t = float(a_prev) + pseudo_trials * s_bar_t
    b_t = float(b_prev) + pseudo_trials * (1.0 - s_bar_t)

    n_prev = float(a_prev) + float(b_prev)
    n_t = a_t + b_t
    mean_t = a_t / n_t
    var_t = (mean_t * (1.0 - mean_t)) / (n_t + 1.0)
    w_t = n_prev / n_t if n_t > 0 else 1.0

    return {
        "alpha": float(a_t),
        "beta": float(b_t),
        "mean": float(mean_t),
        "variance": float(var_t),
        "effective_sample_size": float(n_t),
        "pseudo_trials_added": float(pseudo_trials),
        "kappa_mad": float(kappa_t),
        "s_bar": float(s_bar_t),
        "shrinkage_weight": float(w_t),
    }


# =============================================================================
# 7. Scientific Evidence Scale & Credible Intervals
# =============================================================================

def classify_bayes_factor_jeffreys(bf: float) -> Tuple[str, str, str]:
    """Classifies Bayes Factor (JBF_10) on Sir Harold Jeffreys' scientific evidence scale."""
    if bf >= 100.0:
        return "DECISIVE_BULLISH", "👑 Decisive Bullish Evidence (BF ≥ 100)", "#00ff88"
    if bf >= 30.0:
        return "VERY_STRONG_BULLISH", "🟢 Very Strong Bullish Evidence (30 ≤ BF < 100)", "#00ff88"
    if bf >= 10.0:
        return "STRONG_BULLISH", "🟢 Strong Bullish Evidence (10 ≤ BF < 30)", "#22c55e"
    if bf >= 3.16:
        return "SUBSTANTIAL_BULLISH", "🔵 Substantial Bullish Evidence (3.2 ≤ BF < 10)", "#38bdf8"
    if bf >= 1.05:
        return "ANECDOTAL_BULLISH", "🔹 Anecdotal Bullish Bias (1.0 < BF < 3.2)", "#60a5fa"
    if bf >= 0.95:
        return "INCONCLUSIVE", "⚖️ Inconclusive / Neutral Equilibrium (BF ≈ 1.0)", "#ffd166"
    if bf >= 0.316:
        return "ANECDOTAL_BEARISH", "🔸 Anecdotal Bearish Bias (0.32 < BF < 0.95)", "#fbbf24"
    if bf >= 0.10:
        return "SUBSTANTIAL_BEARISH", "🔴 Substantial Bearish Evidence (0.10 ≤ BF < 0.32)", "#f87171"
    if bf >= 0.033:
        return "STRONG_BEARISH", "🔴 Strong Bearish Evidence (0.033 ≤ BF < 0.10)", "#ef4444"
    if bf >= 0.01:
        return "VERY_STRONG_BEARISH", "🔻 Very Strong Bearish Evidence (0.01 ≤ BF < 0.033)", "#ff4d6d"
    return "DECISIVE_BEARISH", "🔻 Decisive Bearish Evidence (BF < 0.01)", "#ff4d6d"


def compute_beta_credible_interval(alpha: float, beta: float, level: float = 0.95) -> Tuple[float, float]:
    """Computes exact (or analytical Normal approximation) Bayesian Credible Interval for Beta(alpha, beta)."""
    alpha = max(0.1, float(alpha))
    beta = max(0.1, float(beta))
    tail = (1.0 - level) / 2.0

    if HAS_SCIPY:
        low = float(stats.beta.ppf(tail, alpha, beta))
        high = float(stats.beta.ppf(1.0 - tail, alpha, beta))
        return round(low, 4), round(high, 4)

    mean = alpha / (alpha + beta)
    var = (alpha * beta) / (((alpha + beta) ** 2) * (alpha + beta + 1.0))
    std = math.sqrt(max(1e-9, var))
    z = 1.95996
    return round(max(0.01, min(0.99, mean - z * std)), 4), round(max(0.01, min(0.99, mean + z * std)), 4)


def compute_epistemic_entropy_bits(p: float) -> float:
    """Computes Shannon information entropy H(p) = -p*log2(p) - (1-p)*log2(1-p)."""
    p = max(1e-7, min(1.0 - 1e-7, float(p)))
    q = 1.0 - p
    return round(float(-(p * math.log2(p) + q * math.log2(q))), 4)


def _choice_to_binary_distribution(
    jev_choice: str,
    jev_confidence: float,
    choice_probs: Optional[dict] = None,
) -> List[float]:
    """Maps a Jev Choice primitive onto the binary directional simplex [q_up, q_down]."""
    if choice_probs and isinstance(choice_probs, dict):
        p_bull = sum(float(v) for k, v in choice_probs.items() if "LONG" in str(k).upper() or "BUY" in str(k).upper())
        p_bear = sum(float(v) for k, v in choice_probs.items() if "SHORT" in str(k).upper() or "SELL" in str(k).upper())
        p_neut = sum(float(v) for k, v in choice_probs.items() if "NEUTRAL" in str(k).upper() or "HOLD" in str(k).upper())
        tot = p_bull + p_bear + p_neut
        if tot > 0:
            q_up = float(np.clip((p_bull + 0.5 * p_neut) / tot, 0.02, 0.98))
            return [q_up, 1.0 - q_up]

    act = str(jev_choice or "NEUTRAL").upper()
    conf = float(np.clip(jev_confidence, 0.50, 0.98))
    if "STRONG_LONG" in act or "STRONG_BUY" in act:
        q_up = float(np.clip(0.50 + 0.65 * (conf - 0.50) + 0.12, 0.55, 0.95))
    elif "LONG" in act or "BUY" in act:
        q_up = float(np.clip(0.50 + 0.50 * (conf - 0.50) + 0.05, 0.52, 0.85))
    elif "STRONG_SHORT" in act or "STRONG_SELL" in act:
        q_up = float(np.clip(0.50 - 0.65 * (conf - 0.50) - 0.12, 0.05, 0.45))
    elif "SHORT" in act or "SELL" in act:
        q_up = float(np.clip(0.50 - 0.50 * (conf - 0.50) - 0.05, 0.15, 0.48))
    else:
        q_up = 0.50
    return [q_up, 1.0 - q_up]


# =============================================================================
# 8. Financial Horizon Forecaster (Algorithm 1 Jev-CT + Continuous Envelope)
# =============================================================================

def compute_bayesian_horizon_forecast(
    horizon_name: str,
    prior_prob: float,
    jev_noul: float,
    jev_choice: str,
    jev_confidence: float,
    features: dict,
    tau_minutes: int = 10,
    conviction_score: Optional[float] = None,
    opt_configs: Optional[dict] = None,
    jev_noul_down: Optional[float] = None,
    choice_probs: Optional[dict] = None,
    meta_score_dist: Optional[Sequence[float]] = None,
    pi_syn_hat: Optional[Sequence[float]] = None,
    tikhonov_eta: float = 0.01,
    alpha_coh: float = 2.0,
    beta_js: float = 5.0,
    evidence_cap_b: float = 3.0,
) -> Dict[str, Any]:
    """
    Executes the Jev-CT (MDPI Mathematics Revision 1) pipeline for horizon tau:
      1. Odds-Space Bregman Projection (Thm. 2, Prop. 5) of parallel Noul marginals r = (r_up, r_down).
      2. Cross-Primitive JS Discrepancy Delta_JS = JS(p* || q_choice) (Eq. 18).
      3. Median-Centered Lipschitz MAD Confidence kappa_MAD(s_meta) (Def. 2, Lemma 1(iv)).
      4. Coherence-Tempered Learning Rate gamma_CT = kappa_MAD * exp(-alpha*delta - beta*Delta_JS) (Eq. 19).
      5. Financial Comparative Advantage gamma_tau & Walk-Forward Empirical Shrinkage omega_edge.
      6. Null-State Anchored Prior-Deconvolved Capped Gibbs Update (Algorithm 1, Eq. 20, Thm. 1 & 4).
      7. Appendix A Ordinal-to-Beta Conjugate Bridge (Prop. 9) & Continuous Lognormal Price Envelope.
    """
    curr_price = float(features.get("price", 100.0))
    atr = float(features.get("atr_14", curr_price * 0.002))
    decimals = 3 if curr_price < 15 else 2
    opt = opt_configs or features.get("opt_configs") or {}
    h_str = f"{tau_minutes}m" if tau_minutes in [1, 10, 30] else "1h"

    prior_prob = float(np.clip(prior_prob, 0.02, 0.98))
    prior_dist = [prior_prob, 1.0 - prior_prob]

    # Step 1: Parallel Noul Marginals & Odds-Space Bregman Projection
    r_up = float(np.clip(jev_noul, 0.02, 0.98))
    r_down = float(np.clip(jev_noul_down, 0.02, 0.98)) if jev_noul_down is not None else (1.0 - r_up)
    proj = odds_space_bregman_projection([r_up, r_down], tol=1e-12)
    p_star = proj["p_star"]
    delta_coh = proj["delta"]
    p_star_up = float(np.clip(p_star[0], 0.02, 0.98))

    # Step 2: Cross-Primitive JS Discrepancy
    q_choice = _choice_to_binary_distribution(jev_choice, jev_confidence, choice_probs=choice_probs)
    delta_js = compute_js_divergence(p_star, q_choice)

    # Step 3: Median-Centered Lipschitz MAD Confidence
    if meta_score_dist is not None and len(meta_score_dist) >= 2:
        s_meta = list(meta_score_dist)
    elif abs(p_star_up - 0.50) < 1e-6 and str(jev_choice).upper() in ["NEUTRAL", "HOLD", "HOLD_CASH"] and jev_confidence <= 0.50:
        s_meta = [0.2, 0.2, 0.2, 0.2, 0.2]
    else:
        s_meta = _synthesize_score_distribution(jev_confidence, conviction_score=conviction_score, n_levels=5)

    kappa_mad = compute_mad_confidence(s_meta)["kappa_mad"]

    # Step 4: Jev-CT Adaptive Learning Rate
    gamma_ct = compute_coherence_tempered_rate(
        kappa_mad=kappa_mad,
        delta=delta_coh,
        delta_js=delta_js,
        alpha=alpha_coh,
        beta=beta_js,
    )

    # Step 5: Financial Horizon Comparative Advantage & Walk-Forward Empirical Shrinkage
    gamma_tau = HORIZON_SEMANTIC_WEIGHTS.get(tau_minutes, 0.85)
    cm_edge = 0.0
    if opt:
        cm_data = opt.get("confusion_matrix", {}).get(h_str, {}) or features.get("confusion_matrix", {}).get(h_str, {})
        cm_edge = float(cm_data.get("edge", opt.get(h_str, {}).get("edge", 0.0)))
        if cm_edge == 0.0 and opt.get(h_str, {}).get("obj"):
            cm_edge = float(opt[h_str]["obj"]) * 2.0
    omega_edge = float(np.clip(0.60 + 0.07 * cm_edge, 0.20, 1.35))

    effective_jev_weight = float(gamma_ct * gamma_tau * omega_edge)

    # Step 6: Null-State Anchoring & Capped Jev-CT Gibbs Update (Algorithm 1, Eq. 20)
    if pi_syn_hat is not None and len(pi_syn_hat) == 2:
        a0, a1 = max(1e-4, float(pi_syn_hat[0])), max(1e-4, float(pi_syn_hat[1]))
        anchor_syn = [a0 / (a0 + a1), a1 / (a0 + a1)]
    else:
        anchor_syn = [0.50, 0.50]

    ct_res = jev_ct_update(
        prior_dist=prior_dist,
        p_star=p_star,
        pi_syn_hat=anchor_syn,
        gamma_t=effective_jev_weight,
        eta=tikhonov_eta,
        structured_likelihood=None,
        kappa_mad=kappa_mad,
        evidence_cap_b=evidence_cap_b,
        alpha_coh=alpha_coh,
        beta_js=beta_js,
    )

    posterior_prob = float(np.clip(ct_res["posterior"][0], 0.02, 0.98))
    raw_jbf = ct_res["deconvolution"]["jbf_01"]
    log_raw_jbf = ct_res["deconvolution"]["log_jbf_01"]
    log_bf = effective_jev_weight * log_raw_jbf
    bayes_factor = float(math.exp(np.clip(log_bf, -10.0, 10.0)))

    b_t = ct_res["B_t"]
    thm4_tv_bound = math.tanh(0.5 * gamma_ct * b_t)
    thm4_kl_bound = 0.5 * ((gamma_ct * b_t) ** 2)
    thm4_uniform_ceiling = math.tanh(0.5 * kappa_mad)
    thm4_capped_tv_bound = ct_res["theorem4_capped_tv_bound"]

    # Step 7: Appendix A Ordinal-to-Beta Conjugate Bridge (Proposition 9)
    prior_entropy = compute_epistemic_entropy_bits(prior_prob)
    n_prior = 10.0 * max(0.08, 1.0 - prior_entropy) + 4.0
    alpha_0 = n_prior * prior_prob
    beta_0 = n_prior * (1.0 - prior_prob)

    m0_horizon = 5.0 * gamma_tau * omega_edge * math.exp(-alpha_coh * delta_coh - beta_js * delta_js)
    pseudo_trials_bridge = m0_horizon * kappa_mad
    alpha_post = float(alpha_0 + pseudo_trials_bridge * p_star_up)
    beta_post = float(beta_0 + pseudo_trials_bridge * (1.0 - p_star_up))

    beta_mean = alpha_post / (alpha_post + beta_post)
    beta_var = (alpha_post * beta_post) / (((alpha_post + beta_post) ** 2) * (alpha_post + beta_post + 1.0))
    beta_ci_95 = compute_beta_credible_interval(alpha_post, beta_post, level=0.95)
    entropy_bits = compute_epistemic_entropy_bits(posterior_prob)
    bf_code, bf_badge, bf_color = classify_bayes_factor_jeffreys(bayes_factor)

    # Step 8: Continuous Lognormal Predictive Price Distribution & Orthogonal Uncertainty
    gk_vol_1m = float(features.get("daily_vol_est", atr / (curr_price * math.sqrt(14) + 1e-9)))
    if gk_vol_1m <= 0 or math.isnan(gk_vol_1m):
        gk_vol_1m = max(atr / curr_price, 0.001)

    sigma_diffusion = gk_vol_1m * math.sqrt(max(1.0, float(tau_minutes)))
    w_dyn = features.get("wave_dynamics", {})
    z_wave_key = f"z_pred_{tau_minutes}m" if tau_minutes in [1, 10, 30] else "z_pred_1h"
    mu_prior = float(w_dyn.get(z_wave_key, 0.0)) * sigma_diffusion * 0.40

    if HAS_SCIPY:
        z_jev = float(stats.norm.ppf(posterior_prob))
    else:
        z_jev = math.sqrt(2.0) * math.erf(2.0 * posterior_prob - 1.0) if hasattr(math, "erf") else (logit(posterior_prob) * 0.6)
    mu_jev = float(np.clip(z_jev, -3.0, 3.0)) * sigma_diffusion * 0.50

    tau_prior = 1.0 / (sigma_diffusion ** 2 + 1e-9)
    tau_jev = tau_prior * effective_jev_weight
    mu_post = (tau_prior * mu_prior + tau_jev * mu_jev) / (tau_prior + tau_jev)
    sigma_param_var = 1.0 / (tau_prior + tau_jev)
    sigma_pred_total = math.sqrt(sigma_param_var + (sigma_diffusion ** 2))

    expected_fwd_price = round(curr_price * math.exp(mu_post), decimals)
    pred_lower_95 = round(curr_price * math.exp(mu_post - 1.95996 * sigma_pred_total), decimals)
    pred_upper_95 = round(curr_price * math.exp(mu_post + 1.95996 * sigma_pred_total), decimals)

    sgn = 1.0 if posterior_prob >= 0.50 else -1.0
    var_95_amount = abs(curr_price - (pred_lower_95 if sgn >= 0 else pred_upper_95))
    protective_stop = round(curr_price - sgn * max(var_95_amount * 0.70, atr * 0.75), decimals)

    default_d = 0.02 if tau_minutes == 1 else (0.03 if tau_minutes == 10 else (0.035 if tau_minutes == 30 else 0.04))
    delta_band = opt.get(h_str, {}).get("delta", default_d) if opt else default_d

    if posterior_prob >= 0.50 + delta_band * 2.0:
        action, badge_class, color = "STRONG_LONG", "card-buy", "#00ff88"
    elif posterior_prob >= 0.50 + delta_band:
        action, badge_class, color = "LEAN_LONG", "card-buy", "#22c55e"
    elif posterior_prob <= 0.50 - delta_band * 2.0:
        action, badge_class, color = "STRONG_SHORT", "card-sell", "#ff4d6d"
    elif posterior_prob <= 0.50 - delta_band:
        action, badge_class, color = "LEAN_SHORT", "card-sell", "#ef4444"
    elif jev_choice not in ["NEUTRAL", "HOLD", "HOLD_CASH"] and abs(posterior_prob - 0.50) >= delta_band * 0.7:
        action = jev_choice
        is_bull = "LONG" in action or "BUY" in action
        badge_class, color = ("card-buy", "#22c55e") if is_bull else ("card-sell", "#ef4444")
    else:
        action, badge_class, color = "NEUTRAL", "card-neutral", "#ffd166"

    pred_dist = {
        "expected_price": expected_fwd_price,
        "pred_forward_price": expected_fwd_price,
        "ci_95_lower": pred_lower_95,
        "ci_95_upper": pred_upper_95,
        "credible_price_interval_95": {"price_lower_95": pred_lower_95, "price_upper_95": pred_upper_95},
        "expected_return_bps": round(mu_post * 10000.0, 1),
        "predictive_vol_pct": round(sigma_pred_total * 100.0, 2),
        "var_95_amount": round(var_95_amount, decimals),
        "protective_stop_loss": protective_stop,
        "indicative_protective_stop": protective_stop,
        "take_profit_target": expected_fwd_price,
        "indicative_delta": round(expected_fwd_price - curr_price, decimals),
        "indicative_delta_pct": round(((expected_fwd_price / curr_price) - 1.0) * 100.0, 2),
    }

    jev_bayes_diag = {
        "framework": "Jev-CT (MDPI Mathematics r1)",
        "null_state_anchor_pi_syn": [round(v, 4) for v in anchor_syn],
        "tikhonov_floor_eta": round(tikhonov_eta, 4),
        "evidence_cap_b": evidence_cap_b,
        "evidence_was_capped": ct_res["deconvolution"]["was_capped"],
        "floor_bias_bound": round(ct_res["deconvolution"]["floor_bias_bound"], 5),
        "bregman_projected_p_star": [round(v, 4) for v in p_star],
        "bregman_lambda_star": round(proj["lambda_star"], 6),
        "bregman_divergence": round(proj["bregman_divergence"], 6),
        "coherence_defect_delta": round(delta_coh, 4),
        "coherence_defect_normalized": round(proj["delta_normalized"], 4),
        "cross_primitive_js_nats": round(delta_js, 5),
        "mad_confidence_kappa": round(kappa_mad, 4),
        "coherence_tempered_rate_gamma": round(gamma_ct, 4),
        "effective_tempering_rate": round(effective_jev_weight, 4),
        "deconvolved_jbf_raw": round(raw_jbf, 3),
        "ood_bias_B_t": round(b_t, 4),
        "theorem4_tv_bound": round(thm4_tv_bound, 4),
        "theorem4_kl_bound": round(thm4_kl_bound, 4),
        "theorem4_uniform_tv_ceiling": round(thm4_uniform_ceiling, 4),
        "theorem4_capped_tv_bound": round(thm4_capped_tv_bound, 4) if thm4_capped_tv_bound is not None else None,
        "theorem4_reactive_B_bar": round(ct_res["theorem4_reactive_B_bar"], 2),
        "variational_free_energy": round(ct_res["variational_objective"], 5),
        "bridge_pseudo_trials": round(pseudo_trials_bridge, 3),
    }

    uncertainty_decomp = {
        "epistemic_entropy_bits": entropy_bits,
        "epistemic_param_std": round(math.sqrt(sigma_param_var), 5),
        "aleatoric_diffusion_std": round(sigma_diffusion, 5),
        "total_predictive_std": round(sigma_pred_total, 5),
        "information_certainty": round(max(0.0, 1.0 - entropy_bits), 4),
        "horizon_semantic_weight_gamma": round(gamma_tau, 3),
        "walk_forward_shrinkage_omega": round(omega_edge, 3),
        "jev_safebayes_gamma": round(gamma_ct, 4),
        "jev_ct_gamma": round(gamma_ct, 4),
        "coherence_defect_delta": round(delta_coh, 4),
        "cross_primitive_js_nats": round(delta_js, 5),
        "mad_confidence_kappa": round(kappa_mad, 4),
        "theorem4_tv_bound": round(thm4_tv_bound, 4),
        "evidence_cap_b": evidence_cap_b,
    }

    return {
        "horizon": f"{tau_minutes}min forward ({tau_minutes} bar{'s' if tau_minutes > 1 else ''})",
        "tau_minutes": tau_minutes,
        "action": action,
        "badge_class": badge_class,
        "color": color,
        "prob_up": round(posterior_prob, 4),
        "posterior_prob_up": round(posterior_prob, 4),
        "prior_prob_up": round(prior_prob, 4),
        "jev_noul": round(p_star_up, 4),
        "jev_confidence": round(jev_confidence, 4),
        "jev_choice": jev_choice,
        "bayes_factor": round(bayes_factor, 3),
        "log_bayes_factor": round(log_bf, 3),
        "evidence_classification": bf_code,
        "evidence_badge": bf_badge,
        "evidence_color": bf_color,
        "beta_posterior": {
            "alpha": round(alpha_post, 2),
            "beta": round(beta_post, 2),
            "mean": round(beta_mean, 4),
            "variance": round(beta_var, 6),
            "ci_95": beta_ci_95,
            "effective_sample_size": round(alpha_post + beta_post, 2),
        },
        "epistemic_entropy_bits": entropy_bits,
        "predictive_distribution": pred_dist,
        "continuous_predictive": pred_dist,
        "uncertainty_decomposition": uncertainty_decomp,
        "jev_bayes_diagnostics": jev_bayes_diag,
    }


def compute_multi_horizon_bayesian_forecast(
    prior_res: dict,
    jev_answers: dict,
    features: dict,
    opt_configs: Optional[dict] = None,
    config: Optional[JevCTConfig] = None,
    pi_syn_hat: Optional[Sequence[float]] = None,
) -> Dict[str, Any]:
    """
    Computes complete Multi-Horizon Jev-CT Forecast across 1m, 10m, 30m, and 1h horizons.
    """
    cfg = config or JevCTConfig()
    opt = opt_configs or features.get("opt_configs") or {}
    ans = jev_answers or {}

    meta_score_raw = ans.get("signal_clarity_score", {})
    meta_score_dist = None
    if isinstance(meta_score_raw, dict):
        probs_obj = meta_score_raw.get("probabilities") or meta_score_raw.get("distribution")
        if isinstance(probs_obj, list) and len(probs_obj) >= 2:
            meta_score_dist = probs_obj
        elif isinstance(probs_obj, dict) and len(probs_obj) >= 2:
            try:
                sorted_keys = sorted(probs_obj.keys(), key=lambda x: float(x))
                meta_score_dist = [float(probs_obj[k]) for k in sorted_keys]
            except Exception:
                meta_score_dist = None

    conv_val = None
    if isinstance(ans.get("momentum_conviction_score"), dict):
        raw_c = ans["momentum_conviction_score"].get("score")
        if raw_c is not None:
            conv_val = float(raw_c)

    horizon_results: Dict[str, Dict[str, Any]] = {}
    for h_key, fwd_key, tau_min, default_conf in HORIZON_KEYS:
        h_prior = prior_res.get(fwd_key, {}).get("prob_up", 0.50)
        noul_obj = ans.get(f"prob_up_{h_key}", {})
        h_noul = noul_obj.get("noul", h_prior) if isinstance(noul_obj, dict) else h_prior

        noul_dn_obj = ans.get(f"prob_down_{h_key}", {})
        h_noul_dn = noul_dn_obj.get("noul") if isinstance(noul_dn_obj, dict) else None

        act_obj = ans.get(f"signal_{h_key}_action", {})
        h_act = act_obj.get("choice", prior_res.get(fwd_key, {}).get("action", "NEUTRAL")) if isinstance(act_obj, dict) else prior_res.get(fwd_key, {}).get("action", "NEUTRAL")
        h_conf = act_obj.get("confidence", default_conf) if isinstance(act_obj, dict) else default_conf
        h_choice_probs = act_obj.get("probabilities") if isinstance(act_obj, dict) else None

        horizon_results[h_key] = compute_bayesian_horizon_forecast(
            horizon_name=h_key,
            prior_prob=h_prior,
            jev_noul=h_noul,
            jev_choice=h_act,
            jev_confidence=h_conf,
            features=features,
            tau_minutes=tau_min,
            conviction_score=conv_val,
            opt_configs=opt,
            jev_noul_down=h_noul_dn,
            choice_probs=h_choice_probs,
            meta_score_dist=meta_score_dist,
            pi_syn_hat=pi_syn_hat,
            tikhonov_eta=cfg.tikhonov_eta,
            alpha_coh=cfg.alpha_coh,
            beta_js=cfg.beta_js,
            evidence_cap_b=cfg.evidence_cap_b,
        )

    res_1m, res_10m, res_30m, res_1h = (
        horizon_results["1m"],
        horizon_results["10m"],
        horizon_results["30m"],
        horizon_results["1h"],
    )

    post_probs = [h["posterior_prob_up"] for h in (res_1m, res_10m, res_30m, res_1h)]
    avg_post_prob = float(np.mean(post_probs))
    bull_count = sum(1 for p in post_probs if p >= 0.52)
    bear_count = sum(1 for p in post_probs if p <= 0.48)

    if bull_count == 4:
        alignment = "STRONG_BULLISH_ALIGNMENT (4/4 Bayesian Up)"
    elif bear_count == 4:
        alignment = "STRONG_BEARISH_ALIGNMENT (4/4 Bayesian Down)"
    elif bull_count >= 3:
        alignment = "MODERATE_BULLISH_BIAS (3/4 Bayesian Up)"
    elif bear_count >= 3:
        alignment = "MODERATE_BEARISH_BIAS (3/4 Bayesian Down)"
    else:
        alignment = "DIVERGENT_CHOP / NEUTRAL"

    compound_bf = res_1m["bayes_factor"] * res_10m["bayes_factor"] * res_30m["bayes_factor"] * res_1h["bayes_factor"]
    geometric_bf = round(compound_bf ** 0.25, 3)

    return {
        "engine": "JEV_CT_SYSTEM_ONE_R1",
        "alignment": alignment,
        "average_posterior_prob_up": round(avg_post_prob, 4),
        "geometric_mean_bayes_factor": geometric_bf,
        "multi_horizon_geometric_mean_bf": geometric_bf,
        "horizons": horizon_results,
        "forward_1m": res_1m,
        "forward_10m": res_10m,
        "forward_30m": res_30m,
        "forward_1h": res_1h,
        "forward_projections": {
            "current_price": features["price"],
            "pred_1m": res_1m["predictive_distribution"]["expected_price"],
            "pred_10m": res_10m["predictive_distribution"]["expected_price"],
            "pred_30m": res_30m["predictive_distribution"]["expected_price"],
            "pred_1h": res_1h["predictive_distribution"]["expected_price"],
            "exp_1h_change_pct": res_1h["predictive_distribution"]["indicative_delta_pct"],
            "ci_95_lower_10m": res_10m["predictive_distribution"]["ci_95_lower"],
            "ci_95_upper_10m": res_10m["predictive_distribution"]["ci_95_upper"],
            "ci_95_lower_1h": res_1h["predictive_distribution"]["ci_95_lower"],
            "ci_95_upper_1h": res_1h["predictive_distribution"]["ci_95_upper"],
        },
    }

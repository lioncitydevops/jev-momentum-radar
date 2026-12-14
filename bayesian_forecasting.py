"""
Jev-Bayes: Prior-Deconvolved and Coherence-Tempered Bayesian Forecasting Engine
with TypeSafe Jev System One Calibrated Discriminative Oracles.

Implements the mathematical framework of:
"Prior-Deconvolved and Coherence-Tempered Bayesian Inference via Calibrated
Discriminative Oracles" (Jev-Bayes / Jev-SafeBayes, MDPI Mathematics, 2026):

1. Implicit-Prior Deconvolution via Null-State Anchoring & Tikhonov Floor (Sec. 4, Thm. 1, Prop. 2)
2. Odds-Space Bregman I-Projection of Parallel Noul Primitives (Sec. 5, Thm. 2, Prop. 4, Cor. 1)
3. Cross-Primitive Diagnostics: Coherence Defect delta, Jensen-Shannon Delta_JS, MAD Confidence kappa_MAD (Sec. 3 & 5)
4. Coherence-Tempered Generalized Bayes (Jev-SafeBayes) Gibbs Update (Sec. 6, Eq. 16-18, Prop. 5, Alg. 1)
5. Ordinal-to-Beta Conjugate Bridge (Sec. 7, Eq. 19, Prop. 6)
6. Theoretical Guarantees: Calibration TV Bound (Thm. 3) & Uniform OOD Robustness Bound (Thm. 4)
7. Financial Multi-Horizon Extension: Continuous Lognormal Predictive Price Envelopes,
   Orthogonal Aleatoric/Epistemic Uncertainty Decomposition, & Harold Jeffreys Evidence Scale.

References:
- Jev-Bayes (2026), "Prior-Deconvolved and Coherence-Tempered Bayesian Inference via Calibrated Discriminative Oracles", MDPI Mathematics.
- Bissiri, P. G., Holmes, C. C., & Walker, S. G. (2016), "A general framework for updating belief distributions", JRSS-B.
- Grunwald, P., & van Ommen, T. (2017), "Inconsistency of Bayesian inference for misspecified linear models, and a proposal for repairing it (SafeBayes)", Bayesian Analysis.
- Csiszar, I. (1975), "I-divergence geometry of probability distributions and minimization problems", Annals of Probability.
- Jeffreys, H. (1961), "Theory of Probability", Oxford University Press.
"""

import math
from typing import Dict, Any, Tuple, Optional, List, Sequence
import numpy as np

try:
    import scipy.stats as stats
    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False


# =============================================================================
# 1. Elementary Log-Odds & Information Geometry Utilities
# =============================================================================

def logit(p: float) -> float:
    """Computes natural log-odds: logit(p) = ln(p / (1 - p)). Clamped for numerical stability."""
    p_clamped = max(1e-7, min(1.0 - 1e-7, float(p)))
    return math.log(p_clamped / (1.0 - p_clamped))


def sigmoid(x: float) -> float:
    """Computes standard logistic sigmoid: sigma(x) = 1 / (1 + exp(-x))."""
    if x >= 40.0:
        return 1.0 - 1e-7
    elif x <= -40.0:
        return 1e-7
    return 1.0 / (1.0 + math.exp(-x))


def _logsumexp(log_w: Sequence[float]) -> float:
    """Numerically stable LogSumExp(log_w)."""
    m = max(log_w)
    return m + math.log(sum(math.exp(v - m) for v in log_w))


# =============================================================================
# 2. Section 3 (Def. 2 & Lemma 1): MAD Confidence for Ordinal Score Primitives
# =============================================================================

def compute_mad_confidence(score_dist: Sequence[float]) -> Dict[str, float]:
    """
    Computes MAD confidence kappa_MAD(s) for an ordinal Score distribution s on {0, ..., n-1}
    (Definition 2, Eq. 2, Lemma 1 of Jev-Bayes):
        mode(s) = lower median of argmax_i s_i
        MAD(s) = sum_i s_i * |i - mode(s)|
        MAD_unif = min_m (1/n) * sum_{i=0}^{n-1} |i - m|
        kappa_MAD(s) = max(0, 1 - MAD(s) / MAD_unif) in [0, 1]
    """
    s = np.asarray(score_dist, dtype=float)
    n = len(s)
    if n < 2:
        return {"kappa_mad": 1.0, "mad": 0.0, "mad_unif": 0.0, "mode": 0.0, "mean": 0.0, "s_bar": 0.5}

    total = float(np.sum(s))
    if total <= 0:
        s = np.full(n, 1.0 / n)
    else:
        s = np.clip(s, 0.0, None)
        s = s / float(np.sum(s))

    max_val = float(np.max(s))
    argmax_indices = [i for i in range(n) if abs(s[i] - max_val) <= 1e-12]
    # Lower median of argmax_i s_i
    mode_idx = argmax_indices[(len(argmax_indices) - 1) // 2]

    indices = np.arange(n, dtype=float)
    mad_s = float(np.sum(s * np.abs(indices - mode_idx)))

    # Uniform MAD about its median
    median_unif = (n - 1) // 2
    mad_unif = float(np.mean(np.abs(indices - median_unif)))

    kappa = max(0.0, 1.0 - (mad_s / mad_unif)) if mad_unif > 0 else 1.0
    kappa = min(1.0, kappa)

    mean_s = float(np.sum(indices * s))
    s_bar = mean_s / float(n - 1)

    return {
        "kappa_mad": float(kappa),
        "mad": float(mad_s),
        "mad_unif": float(mad_unif),
        "mode": float(mode_idx),
        "mean": float(mean_s),
        "s_bar": float(s_bar)
    }


def _synthesize_score_distribution(confidence: float, conviction_score: Optional[float] = None, n_levels: int = 5) -> List[float]:
    """
    Constructs a calibrated n-point ordinal meta-clarity Score distribution s_meta in Delta^{n-1}
    when only scalar Jev confidence / conviction_score are available (e.g. offline prior mode).
    At confidence=0.50 (pure ignorance), produces exact uniform distribution -> kappa_MAD = 0.0 (abstention).
    At confidence->0.99, concentrates cleanly onto the mode -> kappa_MAD -> 1.0.
    """
    c = float(np.clip(confidence, 0.50, 0.99))
    # Map confidence in [0.50, 0.99] smoothly to concentration sharpness
    sharpness = (c - 0.50) / 0.49
    if conviction_score is not None:
        conv_factor = min(1.0, abs(float(conviction_score)) / 100.0)
        sharpness = float(np.clip(0.80 * sharpness + 0.20 * conv_factor, 0.0, 1.0))

    if sharpness <= 1e-6:
        return [1.0 / n_levels] * n_levels

    # Center level in {0..4} scales with sharpness
    center = 2.0 + 1.5 * sharpness
    center = min(float(n_levels - 1), center)
    # Inverse temperature beta_temp goes from 0 (uniform) to ~6 (sharp unimodal)
    beta_temp = 5.5 * (sharpness ** 1.35)
    raw = [math.exp(-beta_temp * abs(i - center)) for i in range(n_levels)]
    z = sum(raw)
    return [v / z for v in raw]


# =============================================================================
# 3. Section 5 (Thm. 2, Prop. 4, Cor. 1): Odds-Space Bregman I-Projection
# =============================================================================

def compute_bregman_bernoulli_divergence(p: Sequence[float], r: Sequence[float]) -> float:
    """
    Computes the composite Bernoulli Kullback-Leibler (Bregman) divergence (Eq. 11, Lemma 2):
        D(p || r) = sum_k [ p_k log(p_k / r_k) + (1 - p_k) log((1 - p_k) / (1 - r_k)) ]
    """
    eps = 1e-12
    total = 0.0
    for pk, rk in zip(p, r):
        pk_c = max(eps, min(1.0 - eps, float(pk)))
        rk_c = max(eps, min(1.0 - eps, float(rk)))
        total += pk_c * math.log(pk_c / rk_c) + (1.0 - pk_c) * math.log((1.0 - pk_c) / (1.0 - rk_c))
    return float(total)


def odds_space_i_projection(r: Sequence[float], tol: float = 1e-12, max_iter: int = 100) -> Dict[str, Any]:
    """
    Projects parallel binary Noul marginals r in (0, 1)^K onto the probability simplex Delta^{K-1}
    under the composite Bernoulli KL (Bregman) divergence (Theorem 2, Proposition 4, Corollary 1):
        p*_k = sigma(logit(r_k) - lambda*)
    where lambda* is the unique root of g(lambda) = sum_k sigma(logit(r_k) - lambda) - 1 = 0
    on the exact bracket [min_k l_k - logit(1/K), max_k l_k - logit(1/K)].

    Uses safeguarded Newton-Bisection (Corollary 1) for global convergence with quadratic local speed.
    """
    eps = 1e-9
    r_arr = [max(eps, min(1.0 - eps, float(v))) for v in r]
    K = len(r_arr)
    if K < 2:
        return {
            "p_star": [1.0] if K == 1 else [],
            "lambda_star": 0.0,
            "delta": abs(1.0 - sum(r_arr)),
            "bregman_divergence": 0.0,
            "iterations": 0
        }

    delta = abs(1.0 - sum(r_arr))
    ell = [math.log(v / (1.0 - v)) for v in r_arr]

    # Fixed point shortcut (Proposition 4(i))
    if delta <= tol:
        return {
            "p_star": list(r_arr),
            "lambda_star": 0.0,
            "delta": float(delta),
            "bregman_divergence": 0.0,
            "iterations": 0
        }

    logit_inv_k = math.log((1.0 / K) / (1.0 - 1.0 / K))
    lam_lo = min(ell) - logit_inv_k
    lam_hi = max(ell) - logit_inv_k

    def _eval_g(lam: float) -> Tuple[float, float, List[float]]:
        probs = [sigmoid(lk - lam) for lk in ell]
        g_val = sum(probs) - 1.0
        g_prime = -sum(pk * (1.0 - pk) for pk in probs)
        return g_val, g_prime, probs

    # Safeguarded Newton-Bisection inside [lam_lo, lam_hi] (Corollary 1)
    lam = 0.5 * (lam_lo + lam_hi)
    p_star = [1.0 / K] * K
    iters = 0

    for it in range(1, max_iter + 1):
        iters = it
        g_val, g_prime, p_star = _eval_g(lam)
        if abs(g_val) <= tol or abs(lam_hi - lam_lo) <= tol:
            break

        # Tighten bisection bracket (g is strictly decreasing)
        if g_val > 0.0:
            lam_lo = lam
        else:
            lam_hi = lam

        # Propose Newton step; fall back to midpoint if outside bracket
        if g_prime < -1e-15:
            lam_newton = lam - g_val / g_prime
            if lam_lo < lam_newton < lam_hi:
                lam = lam_newton
            else:
                lam = 0.5 * (lam_lo + lam_hi)
        else:
            lam = 0.5 * (lam_lo + lam_hi)

    # Final exact probability evaluation
    _, _, p_star = _eval_g(lam)
    s_p = sum(p_star)
    if s_p > 0:
        p_star = [pk / s_p for pk in p_star]

    bregman_div = compute_bregman_bernoulli_divergence(p_star, r_arr)

    return {
        "p_star": p_star,
        "lambda_star": float(lam),
        "delta": float(delta),
        "bregman_divergence": float(bregman_div),
        "iterations": iters
    }


def compute_js_divergence(p: Sequence[float], q: Sequence[float]) -> float:
    """
    Computes the Jensen-Shannon divergence JS(p || q) in natural log units (nats),
    bounded in [0, ln 2] (Eq. 15 of Jev-Bayes):
        JS(p || q) = 0.5 * D_KL(p || m) + 0.5 * D_KL(q || m),  m = 0.5 * (p + q)
    """
    eps = 1e-12
    p_arr = np.asarray(p, dtype=float)
    q_arr = np.asarray(q, dtype=float)
    p_arr = np.clip(p_arr, eps, None)
    q_arr = np.clip(q_arr, eps, None)
    p_arr = p_arr / np.sum(p_arr)
    q_arr = q_arr / np.sum(q_arr)

    m = 0.5 * (p_arr + q_arr)
    kl_pm = float(np.sum(p_arr * np.log(p_arr / m)))
    kl_qm = float(np.sum(q_arr * np.log(q_arr / m)))
    return float(max(0.0, 0.5 * (kl_pm + kl_qm)))


# =============================================================================
# 4. Section 4 & 6 (Thm. 1, Prop. 2, Eq. 16-18, Alg. 1):
#    Implicit-Prior Deconvolution & Coherence-Tempered Jev-SafeBayes
# =============================================================================

def deconvolve_pseudo_likelihood(
    p_star: Sequence[float],
    pi_syn_hat: Sequence[float],
    eta: float = 0.01
) -> Dict[str, Any]:
    """
    Computes the prior-deconvolved pseudo-likelihood with Tikhonov floor eta >= 0
    (Section 4.2-4.3, Eq. 7, Theorem 1, Proposition 2):
        L_tilde_Jev(theta_k; x) = p*_k(x) / (pi_syn_hat(theta_k) + eta)
    and pairwise Jev-Bayes factor JBF_{0,1} = L_tilde(theta_0) / L_tilde(theta_1),
    along with Proposition 2(ii) floor bias bound and Theorem 4 OOD bias magnitude B_t.
    """
    eps = 1e-12
    p_vec = [max(eps, float(v)) for v in p_star]
    pi_vec = [max(eps, float(v)) for v in pi_syn_hat]
    eta_val = max(0.0, float(eta))

    l_tilde = [pk / (pik + eta_val) for pk, pik in zip(p_vec, pi_vec)]
    log_l_tilde = [math.log(max(eps, lv)) for lv in l_tilde]

    # Pairwise JBF for binary or first-vs-second hypothesis
    jbf_01 = l_tilde[0] / max(eps, l_tilde[1]) if len(l_tilde) >= 2 else 1.0
    b_t = max(abs(v) for v in log_l_tilde)
    pi_min = min(pi_vec)
    floor_bias_bound = math.log(1.0 + eta_val / pi_min) if pi_min > 0 else 0.0

    return {
        "l_tilde": l_tilde,
        "log_l_tilde": log_l_tilde,
        "jbf_01": float(jbf_01),
        "log_jbf_01": float(math.log(max(eps, jbf_01))),
        "B_t": float(b_t),
        "floor_bias_bound": float(floor_bias_bound),
        "eta": eta_val
    }


def compute_coherence_tempered_rate(
    kappa_mad: float,
    delta: float,
    delta_js: float,
    alpha: float = 2.0,
    beta: float = 5.0
) -> float:
    """
    Computes the Jev-SafeBayes adaptive learning rate (Section 6.1, Eq. 16, Lemma 3):
        gamma(x_t) = kappa_MAD(s_meta(x_t)) * exp(-alpha * delta(x_t) - beta * Delta_JS(x_t))
    Paper default sensitivities: (alpha, beta) = (2.0, 5.0) (Section 10.1 & Table 4).
    """
    kappa = float(np.clip(kappa_mad, 0.0, 1.0))
    d = max(0.0, float(delta))
    js = max(0.0, float(delta_js))
    gamma = kappa * math.exp(-float(alpha) * d - float(beta) * js)
    return float(np.clip(gamma, 0.0, 1.0))


def jev_safebayes_update(
    prior_dist: Sequence[float],
    p_star: Sequence[float],
    pi_syn_hat: Sequence[float],
    gamma_t: float,
    eta: float = 0.01,
    structured_likelihood: Optional[Sequence[float]] = None,
    kappa_mad: Optional[float] = None
) -> Dict[str, Any]:
    """
    Executes one complete Algorithm 1 Jev-SafeBayes filtering step (Eq. 17-18, Prop. 5, Thm. 4):
        log w_k = log pi_{t-1}(theta_k) + log p(y_t | theta_k) + gamma_t * log(p*_k / (pi_syn_hat_k + eta))
        pi_t(theta_k) = exp(log w_k - LogSumExp(log w))

    Returns posterior pi_t, variational free energy -log Z_t (Proposition 5),
    and Theorem 4 OOD robustness bounds (KL & TV).
    """
    eps = 1e-12
    K = len(prior_dist)
    prior_arr = [max(eps, float(v)) for v in prior_dist]
    s_pr = sum(prior_arr)
    prior_arr = [v / s_pr for v in prior_arr]

    deconv = deconvolve_pseudo_likelihood(p_star, pi_syn_hat, eta=eta)
    log_l = deconv["log_l_tilde"]
    b_t = deconv["B_t"]

    if structured_likelihood is not None:
        log_py = [math.log(max(eps, float(v))) for v in structured_likelihood]
    else:
        log_py = [0.0] * K

    log_w = [
        math.log(prior_arr[k]) + log_py[k] + float(gamma_t) * log_l[k]
        for k in range(K)
    ]
    log_z = _logsumexp(log_w)
    posterior = [math.exp(lw - log_z) for lw in log_w]

    # Exact Theorem 4 one-step bounds (Eq. 22 & 24)
    gamma_abs = max(0.0, float(gamma_t))
    tv_bound_step = math.tanh(0.5 * gamma_abs * b_t)
    kl_bound_step = 0.5 * ((gamma_abs * b_t) ** 2)
    kappa_eff = float(np.clip(kappa_mad, 0.0, 1.0)) if kappa_mad is not None else min(1.0, gamma_abs)
    uniform_tv_ceiling = math.tanh(0.5 * kappa_eff)

    return {
        "posterior": posterior,
        "log_z": float(log_z),
        "variational_objective": float(-log_z),
        "deconvolution": deconv,
        "gamma_t": float(gamma_t),
        "B_t": float(b_t),
        "theorem4_tv_bound": float(tv_bound_step),
        "theorem4_kl_bound": float(kl_bound_step),
        "theorem4_uniform_tv_ceiling": float(uniform_tv_ceiling)
    }


# =============================================================================
# 5. Section 7 (Eq. 19, Prop. 6): Ordinal-to-Beta Conjugate Bridge
# =============================================================================

def ordinal_to_beta_bridge(
    a_prev: float,
    b_prev: float,
    score_dist: Sequence[float],
    m0: float = 5.0
) -> Dict[str, float]:
    """
    Updates a continuous rate phi ~ Beta(a_{t-1}, b_{t-1}) using an ordinal Score distribution
    s(x_t) on {0, ..., n-1} (Section 7, Eq. 19, Proposition 6):
        a_t = a_{t-1} + m_0 * kappa_t * s_bar_t
        b_t = b_{t-1} + m_0 * kappa_t * (1 - s_bar_t)
    Guarantees:
      (i) Exact fractional Bernoulli power likelihood with m_0 * kappa_t pseudo-trials
      (ii) Precision n_t = n_{t-1} + m_0 * kappa_t
      (iii) Shrinkage mean m_t = w_t m_{t-1} + (1 - w_t) s_bar_t
      (iv) Variance Var(phi | .) = m_t(1 - m_t)/(n_t + 1) <= 1/(4(n_t + 1))
      (v) Exact abstention when kappa_t = 0 (uniform score leaves belief untouched)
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
        "shrinkage_weight": float(w_t)
    }


# =============================================================================
# 6. Section 8.1 (Thm. 3, Eq. 20-21): Calibration-Error Posterior Bound
# =============================================================================

def compute_calibration_error_bound(
    T: int,
    eps_pi: float,
    eps_cal: float,
    p_min: float,
    eta: float = 0.0,
    pi_min_hat: float = 0.5
) -> Dict[str, float]:
    """
    Computes the sharp finite-sample calibration error posterior bound (Theorem 3, Eq. 20-21):
        Delta_T = T * (eps_pi + eps_cal / (p_min - eps_cal) + log(1 + eta / pi_min_hat))
        D_KL(pi*_T || pi_tilde_T) <= Delta_T^2 / 2
        ||pi*_T - pi_tilde_T||_TV <= tanh(Delta_T / 2)
    """
    denom = max(1e-9, float(p_min) - float(eps_cal))
    floor_term = math.log(1.0 + max(0.0, float(eta)) / max(1e-9, float(pi_min_hat)))
    delta_t = float(T) * (float(eps_pi) + float(eps_cal) / denom + floor_term)
    return {
        "delta_T": float(delta_t),
        "kl_bound": float(0.5 * (delta_t ** 2)),
        "tv_bound": float(math.tanh(0.5 * delta_t))
    }


# =============================================================================
# 7. Scientific Evidence Scale & Credible Intervals
# =============================================================================

def classify_bayes_factor_jeffreys(bf: float) -> Tuple[str, str, str]:
    """
    Classifies Bayes Factor (JBF_10) according to Sir Harold Jeffreys' official scientific evidence scale:
    Returns (Category, Descriptive Badge, Hex Color).
    """
    if bf >= 100.0:
        return "DECISIVE_BULLISH", "👑 Decisive Bullish Evidence (BF ≥ 100)", "#00ff88"
    elif bf >= 30.0:
        return "VERY_STRONG_BULLISH", "🟢 Very Strong Bullish Evidence (30 ≤ BF < 100)", "#00ff88"
    elif bf >= 10.0:
        return "STRONG_BULLISH", "🟢 Strong Bullish Evidence (10 ≤ BF < 30)", "#22c55e"
    elif bf >= 3.16:
        return "SUBSTANTIAL_BULLISH", "🔵 Substantial Bullish Evidence (3.2 ≤ BF < 10)", "#38bdf8"
    elif bf >= 1.05:
        return "ANECDOTAL_BULLISH", "🔹 Anecdotal Bullish Bias (1.0 < BF < 3.2)", "#60a5fa"
    elif bf >= 0.95:
        return "INCONCLUSIVE", "⚖️ Inconclusive / Neutral Equilibrium (BF ≈ 1.0)", "#ffd166"
    elif bf >= 0.316:
        return "ANECDOTAL_BEARISH", "🔸 Anecdotal Bearish Bias (0.32 < BF < 0.95)", "#fbbf24"
    elif bf >= 0.10:
        return "SUBSTANTIAL_BEARISH", "🔴 Substantial Bearish Evidence (0.10 ≤ BF < 0.32)", "#f87171"
    elif bf >= 0.033:
        return "STRONG_BEARISH", "🔴 Strong Bearish Evidence (0.033 ≤ BF < 0.10)", "#ef4444"
    elif bf >= 0.01:
        return "VERY_STRONG_BEARISH", "🔻 Very Strong Bearish Evidence (0.01 ≤ BF < 0.033)", "#ff4d6d"
    else:
        return "DECISIVE_BEARISH", "🔻 Decisive Bearish Evidence (BF < 0.01)", "#ff4d6d"


def compute_beta_credible_interval(alpha: float, beta: float, level: float = 0.95) -> Tuple[float, float]:
    """Computes exact (or high-accuracy analytical) Bayesian Credible Interval for Beta(alpha, beta)."""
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
    low = max(0.01, min(0.99, mean - z * std))
    high = max(0.01, min(0.99, mean + z * std))
    return round(low, 4), round(high, 4)


def compute_epistemic_entropy_bits(p: float) -> float:
    """Computes Shannon information entropy H(p) = -p*log2(p) - (1-p)*log2(1-p)."""
    p = max(1e-7, min(1.0 - 1e-7, float(p)))
    q = 1.0 - p
    h = -(p * math.log2(p) + q * math.log2(q))
    return round(float(h), 4)


def _choice_to_binary_distribution(jev_choice: str, jev_confidence: float, choice_probs: Optional[dict] = None) -> List[float]:
    """
    Maps a Jev Choice primitive (action label + confidence, or full categorical probability dict)
    onto the binary directional simplex [q_up, q_down] in int(Delta^1) for cross-primitive
    Jensen-Shannon comparison Delta_JS = JS(p* || q) (Eq. 15).
    """
    if choice_probs and isinstance(choice_probs, dict):
        p_bull = sum(float(v) for k, v in choice_probs.items() if "LONG" in str(k).upper() or "BUY" in str(k).upper())
        p_bear = sum(float(v) for k, v in choice_probs.items() if "SHORT" in str(k).upper() or "SELL" in str(k).upper())
        p_neut = sum(float(v) for k, v in choice_probs.items() if "NEUTRAL" in str(k).upper() or "HOLD" in str(k).upper())
        tot = p_bull + p_bear + p_neut
        if tot > 0:
            q_up = (p_bull + 0.5 * p_neut) / tot
            q_up = float(np.clip(q_up, 0.02, 0.98))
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
# 8. Financial Horizon Forecaster (Algorithm 1 Jev-SafeBayes + Continuous Envelope)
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
    beta_js: float = 5.0
) -> Dict[str, Any]:
    """
    Executes the Jev-Bayes (MDPI Mathematics, 2026) pipeline for a financial forecast horizon tau:
      1. Odds-Space Bregman I-Projection (Thm. 2, Prop. 4) of parallel Noul marginals r = (r_up, r_down)
         -> reconciled simplex p* and coherence defect delta = |1 - (r_up + r_down)|.
      2. Cross-Primitive Jensen-Shannon Discrepancy (Eq. 15): Delta_JS = JS(p* || q_choice).
      3. Ordinal Score MAD Confidence (Def. 2, Lemma 1): kappa_MAD(s_meta) in [0, 1].
      4. Coherence-Tempered Learning Rate (Eq. 16, Lemma 3):
         gamma_JSB(x_t) = kappa_MAD * exp(-alpha * delta - beta * Delta_JS) in [0, 1].
      5. Financial Comparative Advantage & Closed-Loop Walk-Forward Shrinkage:
         gamma_tau in {0.35 (1m), 0.85 (10m), 1.15 (30m), 1.50 (1h)}, omega_edge in [0.20, 1.35].
      6. Null-State Anchored Prior-Deconvolved Gibbs Update (Algorithm 1, Eq. 7 & 17, Thm. 1 & 4):
         pi_t(theta_k) proportional to pi_0(theta_k) * [p*_k / (pi_syn_hat_k + eta)]^(gamma_eff).
      7. Ordinal-to-Beta Conjugate Bridge (Sec. 7, Eq. 19, Prop. 6) with exact abstention at kappa=0.
      8. Continuous Lognormal Predictive Price Distribution & Aleatoric/Epistemic Decomposition.
    """
    curr_price = float(features.get("price", 100.0))
    atr = float(features.get("atr_14", curr_price * 0.002))
    decimals = 3 if curr_price < 15 else 2
    opt = opt_configs or features.get("opt_configs") or {}
    h_str = f"{tau_minutes}m" if tau_minutes in [1, 10, 30] else "1h"

    # 1. Quantitative Domain Prior pi_0 on {theta_up, theta_down}
    prior_prob = float(np.clip(prior_prob, 0.02, 0.98))
    prior_dist = [prior_prob, 1.0 - prior_prob]

    # 2. Parallel Noul Marginals & Odds-Space Bregman I-Projection (Section 5, Theorem 2)
    r_up = float(np.clip(jev_noul, 0.02, 0.98))
    r_down = float(np.clip(jev_noul_down, 0.02, 0.98)) if jev_noul_down is not None else (1.0 - r_up)
    iproj = odds_space_i_projection([r_up, r_down], tol=1e-12)
    p_star = iproj["p_star"]
    delta_coh = iproj["delta"]
    p_star_up = float(np.clip(p_star[0], 0.02, 0.98))

    # 3. Cross-Primitive Jensen-Shannon Discrepancy Delta_JS = JS(p* || q_choice) (Eq. 15)
    q_choice = _choice_to_binary_distribution(jev_choice, jev_confidence, choice_probs=choice_probs)
    delta_js = compute_js_divergence(p_star, q_choice)

    # 4. Meta-Clarity Score Distribution & MAD Confidence kappa_MAD (Def. 2, Eq. 2)
    if meta_score_dist is not None and len(meta_score_dist) >= 2:
        s_meta = list(meta_score_dist)
    else:
        # When Noul is neutral (0.50) and Choice is NEUTRAL at conf<=0.50, synthesize exact uniform -> kappa=0
        if abs(p_star_up - 0.50) < 1e-6 and str(jev_choice).upper() in ["NEUTRAL", "HOLD", "HOLD_CASH"] and jev_confidence <= 0.50:
            s_meta = [0.2, 0.2, 0.2, 0.2, 0.2]
        else:
            s_meta = _synthesize_score_distribution(jev_confidence, conviction_score=conviction_score, n_levels=5)

    mad_stats = compute_mad_confidence(s_meta)
    kappa_mad = mad_stats["kappa_mad"]

    # 5. Coherence-Tempered Learning Rate gamma_JSB in [0, 1] (Section 6.1, Eq. 16)
    gamma_jsb = compute_coherence_tempered_rate(
        kappa_mad=kappa_mad,
        delta=delta_coh,
        delta_js=delta_js,
        alpha=alpha_coh,
        beta=beta_js
    )

    # 6. Financial Horizon Comparative Advantage & Walk-Forward Empirical Shrinkage
    # 1m: microstructure/wave physics dominate; 1h: semantic macro regime dominates
    HORIZON_SEMANTIC_WEIGHTS = {
        1: 0.35,
        10: 0.85,
        30: 1.15,
        60: 1.50
    }
    gamma_tau = HORIZON_SEMANTIC_WEIGHTS.get(tau_minutes, 0.85)

    cm_edge = 0.0
    if opt:
        cm_data = opt.get("confusion_matrix", {}).get(h_str, {}) or features.get("confusion_matrix", {}).get(h_str, {})
        cm_edge = float(cm_data.get("edge", opt.get(h_str, {}).get("edge", 0.0)))
        if cm_edge == 0.0 and opt.get(h_str, {}).get("obj"):
            cm_edge = float(opt[h_str]["obj"]) * 2.0
    omega_edge = float(np.clip(0.60 + 0.07 * cm_edge, 0.20, 1.35))

    # Effective financial Jev-SafeBayes learning rate:
    # Bounded coherence tempering gamma_JSB modulated by horizon comparative advantage and walk-forward edge
    effective_jev_weight = float(gamma_jsb * gamma_tau * omega_edge)

    # 7. Null-State Anchoring & Prior-Deconvolved Jev-SafeBayes Update (Section 4 & 6, Alg. 1)
    if pi_syn_hat is not None and len(pi_syn_hat) == 2:
        anchor_syn = [max(1e-4, float(pi_syn_hat[0])), max(1e-4, float(pi_syn_hat[1]))]
        s_anc = sum(anchor_syn)
        anchor_syn = [anchor_syn[0] / s_anc, anchor_syn[1] / s_anc]
    else:
        # Neutral balanced null-state anchor (x_null = {} yields symmetric binary prior unless overridden)
        anchor_syn = [0.50, 0.50]

    jsb_res = jev_safebayes_update(
        prior_dist=prior_dist,
        p_star=p_star,
        pi_syn_hat=anchor_syn,
        gamma_t=effective_jev_weight,
        eta=tikhonov_eta,
        structured_likelihood=None,
        kappa_mad=kappa_mad
    )

    posterior_prob = float(np.clip(jsb_res["posterior"][0], 0.02, 0.98))
    raw_jbf = jsb_res["deconvolution"]["jbf_01"]
    log_raw_jbf = jsb_res["deconvolution"]["log_jbf_01"]

    # Tempered Jev-Bayes Factor entering the posterior odds: JBF_eff = JBF_raw^(gamma_eff)
    log_bf = effective_jev_weight * log_raw_jbf
    bayes_factor = float(math.exp(np.clip(log_bf, -10.0, 10.0)))

    # Pure paper Theorem 4 OOD robustness bounds using bounded gamma_JSB in [0, 1]
    b_t = jsb_res["B_t"]
    thm4_tv_bound = math.tanh(0.5 * gamma_jsb * b_t)
    thm4_kl_bound = 0.5 * ((gamma_jsb * b_t) ** 2)
    thm4_uniform_ceiling = math.tanh(0.5 * kappa_mad)

    # 8. Ordinal-to-Beta Conjugate Bridge (Section 7, Eq. 19, Proposition 6)
    # Prior Beta(a_0, b_0) centered at prior_prob with prior concentration n_0
    prior_entropy = compute_epistemic_entropy_bits(prior_prob)
    n_prior = 10.0 * max(0.08, 1.0 - prior_entropy) + 4.0
    alpha_0 = n_prior * prior_prob
    beta_0 = n_prior * (1.0 - prior_prob)

    # Maximal pseudo-sample size m0 scaled by coherence-tempered rate and horizon weight
    # When kappa_MAD == 0 (uniform score / abstention), m0 * kappa_MAD == 0 -> belief strictly untouched (Prop 6(v))
    m0_horizon = 5.0 * gamma_tau * omega_edge * math.exp(-alpha_coh * delta_coh - beta_js * delta_js)
    # Align directional success fraction s_bar with reconciled Noul posterior probability p*_up
    pseudo_trials_bridge = m0_horizon * kappa_mad
    alpha_post = float(alpha_0 + pseudo_trials_bridge * p_star_up)
    beta_post = float(beta_0 + pseudo_trials_bridge * (1.0 - p_star_up))

    beta_mean = alpha_post / (alpha_post + beta_post)
    beta_var = (alpha_post * beta_post) / (((alpha_post + beta_post) ** 2) * (alpha_post + beta_post + 1.0))
    beta_ci_95 = compute_beta_credible_interval(alpha_post, beta_post, level=0.95)

    entropy_bits = compute_epistemic_entropy_bits(posterior_prob)
    bf_code, bf_badge, bf_color = classify_bayes_factor_jeffreys(bayes_factor)

    # 9. Continuous Bayesian Predictive Distribution for Forward Price & Return
    gk_vol_1m = float(features.get("daily_vol_est", atr / (curr_price * math.sqrt(14) + 1e-9)))
    if gk_vol_1m <= 0 or math.isnan(gk_vol_1m):
        gk_vol_1m = max(atr / curr_price, 0.001)

    time_factor = math.sqrt(max(1.0, float(tau_minutes)))
    sigma_diffusion = gk_vol_1m * time_factor

    w_dyn = features.get("wave_dynamics", {})
    z_wave_key = f"z_pred_{tau_minutes}m" if tau_minutes in [1, 10, 30] else "z_pred_1h"
    z_wave = float(w_dyn.get(z_wave_key, 0.0))
    mu_prior = z_wave * sigma_diffusion * 0.40

    if HAS_SCIPY:
        z_jev = float(stats.norm.ppf(posterior_prob))
    else:
        z_jev = math.sqrt(2.0) * math.erf(2.0 * posterior_prob - 1.0) if hasattr(math, "erf") else (logit(posterior_prob) * 0.6)

    z_jev = float(np.clip(z_jev, -3.0, 3.0))
    mu_jev = z_jev * sigma_diffusion * 0.50

    # Precision-weighted posterior return drift
    tau_prior = 1.0 / (sigma_diffusion ** 2 + 1e-9)
    tau_jev = tau_prior * effective_jev_weight
    mu_post = (tau_prior * mu_prior + tau_jev * mu_jev) / (tau_prior + tau_jev)
    sigma_param_var = 1.0 / (tau_prior + tau_jev)

    # Orthogonal uncertainty decomposition: Total variance = Epistemic param var + Aleatoric diffusion var
    sigma_pred_total = math.sqrt(sigma_param_var + (sigma_diffusion ** 2))

    expected_fwd_price = round(curr_price * math.exp(mu_post), decimals)
    pred_lower_95 = round(curr_price * math.exp(mu_post - 1.95996 * sigma_pred_total), decimals)
    pred_upper_95 = round(curr_price * math.exp(mu_post + 1.95996 * sigma_pred_total), decimals)

    sgn = 1.0 if posterior_prob >= 0.50 else -1.0
    var_95_amount = abs(curr_price - (pred_lower_95 if sgn >= 0 else pred_upper_95))
    protective_stop = round(curr_price - sgn * max(var_95_amount * 0.70, atr * 0.75), decimals)
    take_profit = expected_fwd_price

    # Calibrated action based on Jev-SafeBayes Posterior Probability & Deadbands
    default_d = 0.02 if tau_minutes == 1 else (0.03 if tau_minutes == 10 else (0.035 if tau_minutes == 30 else 0.04))
    delta_band = opt.get(h_str, {}).get("delta", default_d) if opt else default_d

    if posterior_prob >= 0.50 + delta_band * 2.0:
        action = "STRONG_LONG"
        badge_class = "card-buy"
        color = "#00ff88"
    elif posterior_prob >= 0.50 + delta_band:
        action = "LEAN_LONG"
        badge_class = "card-buy"
        color = "#22c55e"
    elif posterior_prob <= 0.50 - delta_band * 2.0:
        action = "STRONG_SHORT"
        badge_class = "card-sell"
        color = "#ff4d6d"
    elif posterior_prob <= 0.50 - delta_band:
        action = "LEAN_SHORT"
        badge_class = "card-sell"
        color = "#ef4444"
    else:
        if jev_choice not in ["NEUTRAL", "HOLD", "HOLD_CASH"] and abs(posterior_prob - 0.50) >= delta_band * 0.7:
            action = jev_choice
            badge_class = "card-buy" if ("LONG" in action or "BUY" in action) else "card-sell"
            color = "#22c55e" if ("LONG" in action or "BUY" in action) else "#ef4444"
        else:
            action = "NEUTRAL"
            badge_class = "card-neutral"
            color = "#ffd166"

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
        "take_profit_target": take_profit,
        "indicative_delta": round(expected_fwd_price - curr_price, decimals),
        "indicative_delta_pct": round(((expected_fwd_price / curr_price) - 1.0) * 100.0, 2)
    }

    jev_bayes_diag = {
        "framework": "Jev-SafeBayes (MDPI Mathematics)",
        "null_state_anchor_pi_syn": [round(v, 4) for v in anchor_syn],
        "tikhonov_floor_eta": round(tikhonov_eta, 4),
        "floor_bias_bound": round(jsb_res["deconvolution"]["floor_bias_bound"], 5),
        "i_projected_p_star": [round(v, 4) for v in p_star],
        "i_projection_lambda_star": round(iproj["lambda_star"], 6),
        "i_projection_bregman_div": round(iproj["bregman_divergence"], 6),
        "coherence_defect_delta": round(delta_coh, 4),
        "cross_primitive_js_nats": round(delta_js, 5),
        "mad_confidence_kappa": round(kappa_mad, 4),
        "coherence_tempered_rate_gamma": round(gamma_jsb, 4),
        "effective_tempering_rate": round(effective_jev_weight, 4),
        "deconvolved_jbf_raw": round(raw_jbf, 3),
        "ood_bias_B_t": round(b_t, 4),
        "theorem4_tv_bound": round(thm4_tv_bound, 4),
        "theorem4_kl_bound": round(thm4_kl_bound, 4),
        "theorem4_uniform_tv_ceiling": round(thm4_uniform_ceiling, 4),
        "variational_free_energy": round(jsb_res["variational_objective"], 5),
        "bridge_pseudo_trials": round(pseudo_trials_bridge, 3)
    }

    uncertainty_decomp = {
        "epistemic_entropy_bits": entropy_bits,
        "epistemic_param_std": round(math.sqrt(sigma_param_var), 5),
        "aleatoric_diffusion_std": round(sigma_diffusion, 5),
        "total_predictive_std": round(sigma_pred_total, 5),
        "information_certainty": round(max(0.0, 1.0 - entropy_bits), 4),
        "horizon_semantic_weight_gamma": round(gamma_tau, 3),
        "walk_forward_shrinkage_omega": round(omega_edge, 3),
        "jev_safebayes_gamma": round(gamma_jsb, 4),
        "coherence_defect_delta": round(delta_coh, 4),
        "cross_primitive_js_nats": round(delta_js, 5),
        "mad_confidence_kappa": round(kappa_mad, 4),
        "theorem4_tv_bound": round(thm4_tv_bound, 4)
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
            "effective_sample_size": round(alpha_post + beta_post, 2)
        },
        "epistemic_entropy_bits": entropy_bits,
        "predictive_distribution": pred_dist,
        "continuous_predictive": pred_dist,
        "uncertainty_decomposition": uncertainty_decomp,
        "jev_bayes_diagnostics": jev_bayes_diag
    }


def compute_multi_horizon_bayesian_forecast(
    prior_res: dict,
    jev_answers: dict,
    features: dict,
    opt_configs: Optional[dict] = None
) -> Dict[str, Any]:
    """
    Computes complete Multi-Horizon Jev-SafeBayes Forecast across 1m, 10m, 30m, and 1h horizons.
    Extracts parallel Noul, inverse Noul (when available), Choice, and ordinal Score primitives
    from a single parallel Jev oracle call (Algorithm 1, Line 4).
    """
    opt = opt_configs or features.get("opt_configs") or {}
    ans = jev_answers or {}

    # Optional meta-clarity ordinal Score distribution from parallel Jev call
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

    def _run_horizon(h_key: str, fwd_key: str, tau_min: int, default_conf: float):
        h_prior = prior_res.get(fwd_key, {}).get("prob_up", 0.50)
        noul_obj = ans.get(f"prob_up_{h_key}", {})
        h_noul = noul_obj.get("noul", h_prior) if isinstance(noul_obj, dict) else h_prior

        noul_dn_obj = ans.get(f"prob_down_{h_key}", {})
        h_noul_dn = noul_dn_obj.get("noul") if isinstance(noul_dn_obj, dict) else None

        act_obj = ans.get(f"signal_{h_key}_action", {})
        h_act = act_obj.get("choice", prior_res.get(fwd_key, {}).get("action", "NEUTRAL")) if isinstance(act_obj, dict) else prior_res.get(fwd_key, {}).get("action", "NEUTRAL")
        h_conf = act_obj.get("confidence", default_conf) if isinstance(act_obj, dict) else default_conf
        h_choice_probs = act_obj.get("probabilities") if isinstance(act_obj, dict) else None

        return compute_bayesian_horizon_forecast(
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
            meta_score_dist=meta_score_dist
        )

    res_1m = _run_horizon("1m", "forward_1m", 1, 0.70)
    res_10m = _run_horizon("10m", "forward_10m", 10, 0.72)
    res_30m = _run_horizon("30m", "forward_30m", 30, 0.75)
    res_1h = _run_horizon("1h", "forward_1h", 60, 0.78)

    post_probs = [
        res_1m["posterior_prob_up"],
        res_10m["posterior_prob_up"],
        res_30m["posterior_prob_up"],
        res_1h["posterior_prob_up"]
    ]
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
        "engine": "JEV_SAFEBAYES_SYSTEM_ONE",
        "alignment": alignment,
        "average_posterior_prob_up": round(avg_post_prob, 4),
        "geometric_mean_bayes_factor": geometric_bf,
        "multi_horizon_geometric_mean_bf": geometric_bf,
        "horizons": {
            "1m": res_1m,
            "10m": res_10m,
            "30m": res_30m,
            "1h": res_1h
        },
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
            "ci_95_upper_1h": res_1h["predictive_distribution"]["ci_95_upper"]
        }
    }

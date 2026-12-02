"""Hypothesis tests, confidence intervals and multiple-testing corrections (project step 4).

Every function works on arrays and, where it makes sense, along the last axis so that thousands of
Monte Carlo replications can be processed at once.
"""
from __future__ import annotations

import numpy as np
from scipy import stats

from . import estimation as est

# --------------------------------------------------------------------------- equidispersion test
# H0: alpha = 0 (Poisson) against alpha > 0 (negative binomial). The tested value lies on the boundary
# of the parameter space, so the likelihood-ratio statistic is NOT chi-squared(1) under H0 but an
# equal mixture of a point mass at 0 and chi-squared(1).
LRT_CRIT_MIXTURE_5 = float(stats.chi2.ppf(0.90, 1))   # 2.7055: P(0.5 chi2_1 >= c) = 0.05
LRT_CRIT_NAIVE_5 = float(stats.chi2.ppf(0.95, 1))     # 3.8415: the (wrong) chi2_1 critical value


def alpha_score_at_poisson(y, e) -> float:
    """Score of alpha at alpha = 0, evaluated at the Poisson MLE: 0.5 * sum[(y - mu)^2 - y].

    Its sign tells whether the constrained MLE of alpha is on the boundary (score <= 0).
    """
    y = np.asarray(y, dtype=float)
    e = np.asarray(e, dtype=float)
    mu = (y.sum() / e.sum()) * e
    return float(0.5 * np.sum((y - mu) ** 2 - y))


def lrt_poisson_vs_nb(y, e) -> float:
    """Likelihood-ratio statistic 2 * (l_NB - l_Poisson), with alpha constrained to be >= 0.

    When the score at alpha = 0 is non-positive the constrained MLE is alpha = 0 and the statistic is 0.
    """
    y = np.asarray(y, dtype=float)
    e = np.asarray(e, dtype=float)
    if alpha_score_at_poisson(y, e) <= 0:
        return 0.0
    lam_nb, alpha, _ = est.nb_mle_point(y, e)
    stat = 2.0 * (est.nb_loglik(lam_nb, alpha, y, e) - est.poisson_loglik(y.sum() / e.sum(), y, e))
    return max(float(stat), 0.0)


def lrt_pvalue(stat):
    """p-value under the 0.5 * delta_0 + 0.5 * chi2_1 mixture (1 when the statistic is 0)."""
    stat = np.asarray(stat, dtype=float)
    return np.where(stat > 0, 0.5 * stats.chi2.sf(stat, 1), 1.0)


def lrt_mixture_cdf(x):
    """CDF of 0.5 * delta_0 + 0.5 * chi2_1."""
    x = np.asarray(x, dtype=float)
    return np.where(x >= 0, 0.5 + 0.5 * stats.chi2.cdf(x, 1), 0.0)


# --------------------------------------------------------------------------- intervals for lambda
def poisson_intervals(t, e_sum, level: float = 0.95) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Wald, likelihood-ratio and exact (Garwood) intervals for lam, with T ~ Poisson(lam * E).

    ``t`` (total count) and ``e_sum`` (total exposure) can be arrays of any matching shape.
    """
    t = np.atleast_1d(np.asarray(t, dtype=float))
    E = np.broadcast_to(np.asarray(e_sum, dtype=float), t.shape)
    a = 1.0 - level
    z = stats.norm.ppf(1 - a / 2)
    lam = t / E

    # Wald: lam_hat +/- z * sqrt(lam_hat / E)
    half = z * np.sqrt(lam / E)
    wald = (lam - half, lam + half)

    # Likelihood ratio: 2 [t log(lam_hat / lam) - E (lam_hat - lam)] = chi2_1(level), solved by bisection
    c = stats.chi2.ppf(level, 1)

    def dev(x):  # deviance at x, 0 at lam_hat
        with np.errstate(divide="ignore", invalid="ignore"):
            out = 2.0 * (np.where(t > 0, t * np.log(lam / x), 0.0) - E * (lam - x))
        return out

    lo, hi = np.zeros_like(lam), lam.copy()          # lower root in (0, lam_hat)
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        above = dev(np.where(mid > 0, mid, 1e-300)) > c
        lo = np.where(above, mid, lo)
        hi = np.where(above, hi, mid)
    lr_lo = np.where(t > 0, 0.5 * (lo + hi), 0.0)
    lo2 = lam.copy()
    hi2 = lam + 10 * np.sqrt(np.maximum(lam, 1.0) / E) * z + c / E   # upper root in (lam_hat, hi2)
    for _ in range(100):
        mid = 0.5 * (lo2 + hi2)
        above = dev(mid) > c
        hi2 = np.where(above, mid, hi2)
        lo2 = np.where(above, lo2, mid)
    lr = (lr_lo, 0.5 * (lo2 + hi2))

    return {"Wald": wald, "Likelihood ratio": lr, "Exact (Garwood)": garwood_interval(t, E, level)}


def garwood_interval(t, e_sum, level: float = 0.95) -> tuple[np.ndarray, np.ndarray]:
    """Exact (Garwood) interval for lam with T ~ Poisson(lam * E): chi-squared quantiles.

    Guaranteed coverage of at least ``level``. Works on arrays of any shape.
    """
    t = np.asarray(t, dtype=float)
    E = np.asarray(e_sum, dtype=float)
    a = 1.0 - level
    lo = np.where(t > 0, stats.chi2.ppf(a / 2, 2 * np.maximum(t, 1)) / (2 * E), 0.0)
    hi = stats.chi2.ppf(1 - a / 2, 2 * t + 2) / (2 * E)
    return lo, hi


def wald_interval(estimate, variance, level: float = 0.95) -> tuple[np.ndarray, np.ndarray]:
    """Normal interval estimate +/- z * sqrt(variance)."""
    z = stats.norm.ppf(1 - (1 - level) / 2)
    half = z * np.sqrt(variance)
    return np.asarray(estimate) - half, np.asarray(estimate) + half


# --------------------------------------------------------------------------- p-values of group tests
def poisson_two_sided_pvalue(t, mu):
    """Exact two-sided p-value for T ~ Poisson(mu): min(1, 2 * min(P(T<=t), P(T>=t)))."""
    t = np.asarray(t)
    lower = stats.poisson.cdf(t, mu)
    upper = stats.poisson.sf(t - 1, mu)
    return np.minimum(1.0, 2.0 * np.minimum(lower, upper))


def normal_two_sided_pvalue(z):
    return 2.0 * stats.norm.sf(np.abs(z))


def nb_moment_matched_pvalue(t, mean, var):
    """Two-sided p-value of a count total whose law is approximated by a negative binomial.

    The negative binomial is matched to the first two moments, ``mean`` and ``var`` (var > mean):
    alpha = (var - mean) / mean^2. Unlike the normal approximation it keeps the right skewness, which
    matters far in the tails (Bonferroni uses very small p-values). Falls back to the Poisson test when
    ``var <= mean``.
    """
    t = np.asarray(t)
    mean = np.asarray(mean, dtype=float)
    var = np.broadcast_to(np.asarray(var, dtype=float), mean.shape)
    alpha = (var - mean) / mean**2
    ok = alpha > 1e-12
    r = np.where(ok, 1.0 / np.where(ok, alpha, 1.0), 1.0)
    prob = r / (r + mean)
    lower = stats.nbinom.cdf(t, r, prob)
    upper = stats.nbinom.sf(t - 1, r, prob)
    nb = np.minimum(1.0, 2.0 * np.minimum(lower, upper))
    return np.where(ok, nb, poisson_two_sided_pvalue(t, mean))


# --------------------------------------------------------------------------- multiple testing
def bonferroni_reject(p, alpha: float = 0.05) -> np.ndarray:
    """Reject H_j when p_j <= alpha / m (m = size of the last axis). Controls the FWER at alpha."""
    p = np.asarray(p)
    return p <= alpha / p.shape[-1]


def bh_reject(p, q: float = 0.05) -> np.ndarray:
    """Benjamini-Hochberg step-up procedure along the last axis.

    Reject the k smallest p-values, where k is the largest i with p_(i) <= i * q / m.
    Controls the FDR at q * m0 / m for independent (or positively dependent) p-values.
    """
    p = np.atleast_2d(np.asarray(p))
    m = p.shape[-1]
    order = np.argsort(p, axis=-1)
    sorted_p = np.take_along_axis(p, order, axis=-1)
    below = sorted_p <= (np.arange(1, m + 1) / m) * q
    k = np.where(below.any(axis=-1), m - np.argmax(below[:, ::-1], axis=-1), 0)   # largest index with True
    reject_sorted = np.arange(m)[None, :] < k[:, None]
    out = np.empty_like(reject_sorted)
    np.put_along_axis(out, order, reject_sorted, axis=-1)
    return out


def rejection_metrics(reject: np.ndarray, is_alt: np.ndarray) -> dict[str, float]:
    """FWER, FDR and power of a rejection matrix (R replications x m hypotheses), with Monte Carlo errors.

    * FWER = P(at least one false rejection)
    * FDR  = E[V / max(R, 1)]
    * power = E[S / m1]  (average proportion of true alternatives detected; NaN if m1 = 0)
    """
    reject = np.asarray(reject, dtype=bool)
    is_alt = np.asarray(is_alt, dtype=bool)
    R = reject.shape[0]
    v = (reject & ~is_alt).sum(axis=1)
    s = (reject & is_alt).sum(axis=1)
    fwer = (v > 0).mean()
    fdp = v / np.maximum(v + s, 1)
    out = {
        "FWER": fwer, "se_FWER": np.sqrt(fwer * (1 - fwer) / R),
        "FDR": fdp.mean(), "se_FDR": fdp.std(ddof=1) / np.sqrt(R),
    }
    m1 = int(is_alt.sum())
    if m1 > 0:
        tp = s / m1
        out.update({"power": tp.mean(), "se_power": tp.std(ddof=1) / np.sqrt(R)})
    else:
        out.update({"power": np.nan, "se_power": np.nan})
    return out

"""Gamma-Poisson Bayesian inference for group rates (project step 5).

Model for group g with total count ``t_g`` over exposure ``e_g``::

    t_g | lam_g ~ Poisson(lam_g * e_g),      lam_g ~ Gamma(shape a, rate b)

The Gamma prior is conjugate: ``lam_g | t_g ~ Gamma(a + t_g, b + e_g)``. All functions are vectorised
over groups (and over Monte Carlo replications) by numpy broadcasting.
"""
from __future__ import annotations

import numpy as np
from scipy import optimize, special, stats


# --------------------------------------------------------------------------- posterior
def posterior_params(t, e, a, b):
    """Shape and rate of the Gamma posterior: (a + t, b + e)."""
    return a + np.asarray(t, dtype=float), b + np.asarray(e, dtype=float)


def posterior_mean(t, e, a, b):
    """Posterior mean (a + t) / (b + e): the Bayes estimator under squared error loss."""
    shape, rate = posterior_params(t, e, a, b)
    return shape / rate


def posterior_mode(t, e, a, b):
    """MAP estimate (a + t - 1) / (b + e), or 0 when the posterior density is decreasing (a + t <= 1)."""
    shape, rate = posterior_params(t, e, a, b)
    return np.maximum(shape - 1.0, 0.0) / rate


def shrinkage_weight(e, b):
    """Weight w = e / (e + b) on the MLE in: posterior mean = w * MLE + (1 - w) * prior mean."""
    e = np.asarray(e, dtype=float)
    return e / (e + b)


def credible_interval(t, e, a, b, level: float = 0.95):
    """Equal-tailed credible interval from the Gamma posterior quantiles."""
    shape, rate = posterior_params(t, e, a, b)
    q = (1.0 - level) / 2.0
    return stats.gamma.ppf(q, shape, scale=1.0 / rate), stats.gamma.ppf(1.0 - q, shape, scale=1.0 / rate)


# --------------------------------------------------------------------------- priors
def prior_from_mean_and_shape(mean: float, shape: float) -> tuple[float, float]:
    """Gamma(a, b) with the given mean a / b and shape a (coefficient of variation 1 / sqrt(a))."""
    return float(shape), float(shape) / float(mean)


def shape_for_extreme_ratio(ratio: float, m: int) -> float:
    """Gamma shape whose expected largest / smallest value among m groups equals ``ratio``.

    The extremes are approximated by the quantiles 1 - 1/(2m) and 1/(2m).
    """
    def f(a):
        return np.log(stats.gamma.ppf(1 - 0.5 / m, a) / stats.gamma.ppf(0.5 / m, a)) - np.log(ratio)
    return float(optimize.brentq(f, 0.2, 20.0))


def marginal_nll(log_params, t, e) -> float:
    """Negative log marginal likelihood of the counts under a Gamma(a, b) prior (a negative binomial).

    P(t) = Gamma(t + a) / (Gamma(a) t!) * (b / (b + e))^a * (e / (b + e))^t, summed over groups.
    """
    a, b = np.exp(log_params)
    t = np.asarray(t, dtype=float)
    e = np.asarray(e, dtype=float)
    ll = (special.gammaln(t + a) - special.gammaln(a) - special.gammaln(t + 1)
          + a * (np.log(b) - np.log(b + e)) + t * (np.log(e) - np.log(b + e)))
    return float(-ll.sum())


def eb_moments(t, e) -> tuple[float, float]:
    """Moment estimate of the Gamma prior from the group rates r_g = t_g / e_g.

    Mean m = mean(r); variance of lam = var(r) - mean(m / e) (sampling noise removed). Returns (a, b)
    with a = m^2 / V and b = m / V, truncating V at a small positive value.
    """
    t = np.asarray(t, dtype=float)
    e = np.asarray(e, dtype=float)
    r = t / e
    m = r.mean()
    v = max(r.var(ddof=1) - np.mean(m / e), 1e-6 * m**2)
    return float(m**2 / v), float(m / v)


def eb_fit(t, e) -> tuple[float, float]:
    """Empirical Bayes: maximise the marginal likelihood over (a, b), starting from the moment estimate."""
    t = np.asarray(t, dtype=float)
    e = np.asarray(e, dtype=float)
    a0, b0 = eb_moments(t, e)
    res = optimize.minimize(marginal_nll, np.log([a0, b0]), args=(t, e), method="L-BFGS-B",
                            bounds=[(np.log(1e-3), np.log(1e6)), (np.log(1e-6), np.log(1e8))])
    a, b = np.exp(res.x)
    return float(a), float(b)


# --------------------------------------------------------------------------- predictive distributions
def predictive_params(t, e, a, b, e_new):
    """Negative binomial (r, p) of the posterior predictive count over an exposure ``e_new``.

    Y_new | t ~ NB(r = a + t, p = (b + e) / (b + e + e_new)), the Poisson law mixed over the Gamma posterior.
    """
    r = a + np.asarray(t, dtype=float)
    p = (b + np.asarray(e, dtype=float)) / (b + np.asarray(e, dtype=float) + e_new)
    return r, p


def predictive_interval(t, e, a, b, e_new, level: float = 0.95):
    """Equal-tailed prediction interval of the posterior predictive (integer limits)."""
    r, p = predictive_params(t, e, a, b, e_new)
    q = (1.0 - level) / 2.0
    return stats.nbinom.ppf(q, r, p), stats.nbinom.ppf(1.0 - q, r, p)


def predictive_logpmf(y, t, e, a, b, e_new):
    r, p = predictive_params(t, e, a, b, e_new)
    return stats.nbinom.logpmf(y, r, p)


def plugin_interval(lam_hat, e_new, level: float = 0.95):
    """Prediction interval of the plug-in Poisson(lam_hat * e_new)."""
    q = (1.0 - level) / 2.0
    mu = np.asarray(lam_hat, dtype=float) * e_new
    return stats.poisson.ppf(q, mu), stats.poisson.ppf(1.0 - q, mu)


def plugin_logpmf(y, lam_hat, e_new):
    """Log-probability of ``y`` under Poisson(lam_hat * e_new); -inf when lam_hat = 0 and y > 0."""
    return stats.poisson.logpmf(y, np.asarray(lam_hat, dtype=float) * e_new)

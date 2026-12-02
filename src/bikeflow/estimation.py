"""Point estimation for count data with exposure (project step 2).

Model for unit i, with count ``y_i`` and exposure ``e_i``:

* Poisson:            Y_i ~ Poisson(lam * e_i)
* Negative binomial:  Y_i | G_i ~ Poisson(lam * e_i * G_i),  G_i ~ Gamma(mean 1, variance alpha)
                      so E[Y_i] = mu_i = lam * e_i  and  Var[Y_i] = mu_i + alpha * mu_i**2  (NB2).
                      alpha -> 0 recovers the Poisson model.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import optimize, special

_LOG_ALPHA_MIN = -14.0  # alpha ~ 8e-7: numerically indistinguishable from Poisson


def _as_arrays(y, e) -> tuple[np.ndarray, np.ndarray]:
    y = np.asarray(y, dtype=float)
    e = np.asarray(e, dtype=float)
    if y.shape != e.shape or y.ndim != 1:
        raise ValueError("y and e must be 1-D arrays of the same length")
    if (y < 0).any() or (e <= 0).any():
        raise ValueError("y must be >= 0 and e must be > 0")
    return y, e


# --------------------------------------------------------------------------- Poisson
def poisson_loglik(lam: float, y, e) -> float:
    """Poisson log-likelihood of the sample at rate ``lam``."""
    y, e = _as_arrays(y, e)
    mu = lam * e
    return float(np.sum(y * np.log(mu) - mu - special.gammaln(y + 1)))


def poisson_mle(y, e) -> float:
    """Closed-form MLE: sum(y) / sum(e)."""
    y, e = _as_arrays(y, e)
    return float(y.sum() / e.sum())


def poisson_mle_numeric(y, e) -> optimize.OptimizeResult:
    """Numerical MLE (minimises the negative log-likelihood in log(lam)) to check the closed form."""
    y, e = _as_arrays(y, e)
    start = np.log(y.mean() / e.mean() + 1e-12) + 0.5  # deliberately off the optimum
    # Per-observation average keeps the gradient tolerance independent of n.
    return optimize.minimize(
        lambda t: -poisson_loglik(np.exp(t[0]), y, e) / len(y), [start], method="BFGS", options={"gtol": 1e-8}
    )


def poisson_mom_mean_rate(y, e) -> float:
    """Alternative moment estimator: average of the unit rates y_i / e_i.

    Unbiased for lam (E[Y_i/e_i] = lam) but not efficient when exposures differ.
    """
    y, e = _as_arrays(y, e)
    return float(np.mean(y / e))


# --------------------------------------------------------------------------- Negative binomial
def nb_loglik(lam: float, alpha: float, y, e) -> float:
    """NB2 log-likelihood with mean mu_i = lam * e_i and variance mu_i + alpha * mu_i**2."""
    y, e = _as_arrays(y, e)
    r = 1.0 / alpha
    mu = lam * e
    return float(np.sum(
        special.gammaln(y + r) - special.gammaln(r) - special.gammaln(y + 1)
        + r * (np.log(r) - np.log(r + mu)) + y * (np.log(mu) - np.log(r + mu))
    ))


def nb_mom(y, e) -> tuple[float, float]:
    """Moment estimators (lam, alpha).

    lam   : first moment, sum(y) / sum(e)
    alpha : second moment, E[(Y-mu)^2 - mu] = alpha * mu^2, so
            alpha = sum((y - mu)^2 - mu) / sum(mu^2) with mu = lam_hat * e. May be negative
            (underdispersion); it is truncated at 0 by the caller if a valid NB is needed.
    """
    y, e = _as_arrays(y, e)
    lam = y.sum() / e.sum()
    mu = lam * e
    alpha = float(np.sum((y - mu) ** 2 - mu) / np.sum(mu ** 2))
    return float(lam), alpha


@dataclass
class NBFit:
    lam: float
    alpha: float
    loglik: float
    se_lam: float
    se_alpha: float
    converged: bool
    n_iter: int

    @property
    def aic(self) -> float:
        return 2 * 2 - 2 * self.loglik


def _numerical_hessian(f, x: np.ndarray, h: float = 1e-4) -> np.ndarray:
    k = len(x)
    H = np.empty((k, k))
    for i in range(k):
        for j in range(i, k):
            di, dj = np.eye(k)[i] * h, np.eye(k)[j] * h
            H[i, j] = H[j, i] = (
                f(x + di + dj) - f(x + di - dj) - f(x - di + dj) + f(x - di - dj)
            ) / (4 * h * h)
    return H


def nb_nll_grad(theta, y: np.ndarray, e: np.ndarray) -> tuple[float, np.ndarray]:
    """Negative log-likelihood of the NB2 model and its gradient in theta = (log lam, log alpha).

    With r = 1/alpha and mu = lam * e:
      d l / d log(lam)   = sum r (y - mu) / (r + mu)
      d l / d r          = sum [psi(y + r) - psi(r) + log r + 1 - log(r + mu) - (r + y) / (r + mu)]
      d l / d log(alpha) = -r * d l / d r
    """
    lam, alpha = np.exp(theta[0]), np.exp(theta[1])
    r = 1.0 / alpha
    mu = lam * e
    ll = np.sum(
        special.gammaln(y + r) - special.gammaln(r) - special.gammaln(y + 1)
        + r * (np.log(r) - np.log(r + mu)) + y * (np.log(mu) - np.log(r + mu))
    )
    g_lam = np.sum(r * (y - mu) / (r + mu))
    dl_dr = np.sum(
        special.digamma(y + r) - special.digamma(r) + np.log(r) + 1 - np.log(r + mu) - (r + y) / (r + mu)
    )
    return -ll, -np.array([g_lam, -r * dl_dr])


def nb_mle_point(y, e) -> tuple[float, float, bool]:
    """Fast MLE of (lam, alpha) without standard errors, for Monte Carlo loops.

    Uses the analytic gradient with L-BFGS-B on the per-observation average (log-space, bounded alpha).
    Returns (lam, alpha, converged). Starts from the moment estimates.
    """
    y, e = _as_arrays(y, e)
    n = len(y)
    lam0, a0 = nb_mom(y, e)
    theta0 = np.log([lam0, max(a0, 1e-2)])

    def fun(t):
        v, g = nb_nll_grad(t, y, e)
        return v / n, g / n

    res = optimize.minimize(
        fun, theta0, jac=True, method="L-BFGS-B",
        bounds=[(None, None), (_LOG_ALPHA_MIN, 10.0)], options={"ftol": 1e-13, "gtol": 1e-9},
    )
    # L-BFGS-B sometimes reports a line-search precision loss at the optimum itself, so convergence
    # is judged on the gradient norm of the per-observation objective as well.
    converged = bool(res.success) or float(np.abs(res.jac).max()) < 1e-6
    return float(np.exp(res.x[0])), float(np.exp(res.x[1])), converged


def nb_mle(y, e, start: tuple[float, float] | None = None) -> NBFit:
    """Maximum likelihood for (lam, alpha), optimised in (log lam, log alpha).

    Standard errors come from the inverse observed information in log-space and the delta method.
    """
    y, e = _as_arrays(y, e)
    if start is None:
        lam0, a0 = nb_mom(y, e)
        start = (lam0, max(a0, 1e-3))
    theta0 = np.array([np.log(start[0]), np.log(start[1])])

    def nll(t):
        return -nb_loglik(np.exp(t[0]), np.exp(max(t[1], _LOG_ALPHA_MIN)), y, e)

    # Optimise the per-observation average so that gradient tolerances do not depend on n.
    res = optimize.minimize(lambda t: nll(t) / len(y), theta0, method="BFGS", options={"gtol": 1e-6})
    theta = res.x
    lam, alpha = float(np.exp(theta[0])), float(np.exp(theta[1]))
    cov_log = np.linalg.inv(_numerical_hessian(nll, theta))  # observed information of the total nll
    se_log = np.sqrt(np.diag(cov_log))
    return NBFit(lam, alpha, -nll(theta), lam * se_log[0], alpha * se_log[1], bool(res.success), int(res.nit))


# --------------------------------------------------------------------------- dispersion diagnostics
def dispersion_summary(y, e) -> dict[str, float]:
    """Moment diagnostics of equidispersion under the fitted Poisson model."""
    y, e = _as_arrays(y, e)
    lam = y.sum() / e.sum()
    mu = lam * e
    pearson = float(np.sum((y - mu) ** 2 / mu))
    return {
        "mean_y": float(y.mean()),
        "var_y": float(y.var(ddof=1)),
        "var_over_mean": float(y.var(ddof=1) / y.mean()),
        "pearson_chi2": pearson,
        "pearson_dispersion": pearson / (len(y) - 1),  # ~ 1 under the Poisson model
    }


def poisson_pmf_mixture(k: np.ndarray, lam: float, e) -> np.ndarray:
    """Fitted marginal P(Y = k): Poisson pmf averaged over the exposures."""
    e = np.asarray(e, dtype=float)
    vals, counts = np.unique(e, return_counts=True)
    w = counts / counts.sum()
    k = np.asarray(k, dtype=float)
    return sum(
        wi * np.exp(special.xlogy(k, lam * v) - lam * v - special.gammaln(k + 1))
        for wi, v in zip(w, vals)
    )


def nb_pmf_mixture(k: np.ndarray, lam: float, alpha: float, e) -> np.ndarray:
    """Fitted marginal P(Y = k) under NB2, averaged over the exposures."""
    e = np.asarray(e, dtype=float)
    vals, counts = np.unique(e, return_counts=True)
    w = counts / counts.sum()
    r = 1.0 / alpha
    out = np.zeros(len(k), dtype=float)
    for wi, v in zip(w, vals):
        mu = lam * v
        out += wi * np.exp(
            special.gammaln(k + r) - special.gammaln(r) - special.gammaln(k + 1)
            + r * (np.log(r) - np.log(r + mu)) + special.xlogy(k, mu) - k * np.log(r + mu)
        )
    return out

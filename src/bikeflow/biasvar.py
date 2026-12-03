"""Bias-variance decomposition of a regression-function estimator (project step 7).

Setting
-------
One continuous covariate ``x`` (here the latitude of the station) and a *known* log-rate function
``g(x) = log lambda*(x)``. A training sample of ``n`` units is drawn, responses are simulated
``Y ~ P(e * exp(g(x)))`` (or the negative binomial with the same mean), and a Poisson GLM with offset
``log e`` and a flexible basis in ``x`` is fitted. The estimate of the log-rate at a profile ``x0`` is
``g_hat(x0) = b(x0)' beta_hat``.

For each profile::

    E[(g_hat - g)^2] = (E g_hat - g)^2  +  Var(g_hat)        (squared bias + variance)

The squared bias comes from the *model class* (polynomial of degree d, spline with k knots): it is the gap between
``g`` and the best element of the class. The variance comes from the sample. The best element is computed exactly
(Poisson GLM on the pseudo-responses ``mu*``), so the Monte Carlo bias can be checked against it, and the variance
is checked against the first-order sandwich ``b(x0)' A^-1 B A^-1 b(x0) / n``.
"""
from __future__ import annotations

import numpy as np
from numpy.polynomial import legendre
from sklearn.preprocessing import SplineTransformer

from .risk import best_in_class, draw_responses, fit_poisson_glm, unit_deviance


# ----------------------------------------------------------------------------- bases
class PolynomialBasis:
    """Legendre polynomials ``P_0 .. P_d`` of ``x`` rescaled to ``[-1, 1]`` (well conditioned up to high degrees)."""

    def __init__(self, degree: int, lo: float, hi: float):
        self.degree, self.lo, self.hi = degree, lo, hi
        self.n_params = degree + 1

    def __call__(self, x):
        z = 2.0 * (np.asarray(x, dtype=float) - self.lo) / (self.hi - self.lo) - 1.0
        return legendre.legvander(z, self.degree)


class SplineBasis:
    """Cubic B-splines with ``n_knots`` equally spaced knots on ``[lo, hi]`` (``n_knots + 2`` columns, with intercept)."""

    def __init__(self, n_knots: int, lo: float, hi: float):
        self.n_knots, self.lo, self.hi = n_knots, lo, hi
        self.n_params = n_knots + 2
        self._st = SplineTransformer(n_knots=n_knots, degree=3, knots=np.linspace(lo, hi, n_knots)[:, None],
                                     include_bias=True, extrapolation="constant")
        self._st.fit(np.array([[lo], [hi]]))

    def __call__(self, x):
        return self._st.transform(np.asarray(x, dtype=float)[:, None])


def make_bases(lo: float, hi: float, max_df: int = 13) -> dict[str, dict[int, object]]:
    """Polynomials of degree 1..max_df-1 and cubic splines with 2..max_df-2 knots, indexed by number of parameters.

    Both families are indexed by their number of parameters ``p`` (``2..max_df``), the common measure of complexity.
    """
    poly = {d + 1: PolynomialBasis(d, lo, hi) for d in range(1, max_df)}
    spline = {k + 2: SplineBasis(k, lo, hi) for k in range(2, max_df - 1)}
    return {"polynomial": poly, "spline": spline}


# ----------------------------------------------------------------------------- the true function
class TrueLogRate:
    """Smooth log-rate function: a Poisson regression of all the data on a cubic spline with quantile knots.

    It plays the role of the truth. It is a different basis family (quantile knots) from the estimators of
    :func:`make_bases` (equally spaced knots, or polynomials), so no estimator reproduces it exactly.
    """

    def __init__(self, x, y, e, n_knots: int = 9):
        self._st = SplineTransformer(n_knots=n_knots, degree=3, knots="quantile", include_bias=True,
                                     extrapolation="constant")
        B = self._st.fit_transform(np.asarray(x, dtype=float)[:, None])
        self.beta, self.converged = fit_poisson_glm(B, np.asarray(y, dtype=float), np.log(e), tol=1e-12, max_iter=100)

    def __call__(self, x):
        return self._st.transform(np.asarray(x, dtype=float)[:, None]) @ self.beta


def residual_dispersion(y, mu) -> float:
    """Moment estimate of ``alpha`` in ``Var(Y) = mu + alpha mu^2``, truncated at 0."""
    y, mu = np.asarray(y, dtype=float), np.asarray(mu, dtype=float)
    return float(max(0.0, np.sum((y - mu) ** 2 - mu) / np.sum(mu ** 2)))


# ----------------------------------------------------------------------------- exact (population) quantities
def best_in_class_bias(basis, x_units, mu_star, e, x_eval, g_eval):
    """Exact bias of the class at the profiles: ``b(x0)' beta_c - g(x0)``, ``beta_c`` the Poisson fit on ``mu*``."""
    X = basis(x_units)
    beta_c, f_c, ok = best_in_class(X, mu_star, np.log(e))
    return basis(x_eval) @ beta_c - g_eval, beta_c, f_c, ok


def sandwich_variance(X, mu_star, f_c, alpha: float, n: int, Xeval, include_noise: bool = True,
                      include_misfit: bool = True) -> np.ndarray:
    """First-order variance of ``Xeval @ beta_hat``: ``diag(Xeval A^-1 B A^-1 Xeval') / n``.

    ``A = mean f_c x x'`` and ``B = mean [Var(Y) + (mu* - f_c)^2] x x'`` with ``Var(Y) = mu* (1 + alpha mu*)``:
    the misfit of the class (``mu* - f_c``) adds variance to the score, as in step 6. ``B`` is linear in the two
    terms, so the variance is exactly the sum of a *noise* part and a *misfit* part (the latter is the variability of
    the best fit across random samples of units, and it exists even without any response noise); the flags select
    one of them.
    """
    var = np.zeros_like(mu_star, dtype=float)
    if include_noise:
        var = var + mu_star * (1.0 + alpha * mu_star)
    if include_misfit:
        var = var + (mu_star - f_c) ** 2
    A = (X * f_c[:, None]).T @ X / len(X)
    B = (X * var[:, None]).T @ X / len(X)
    Ainv_Xe = np.linalg.solve(A, Xeval.T)
    return np.einsum("ik,ij,jk->k", Ainv_Xe, B, Ainv_Xe) / n


# ----------------------------------------------------------------------------- Monte Carlo
def simulate_log_rate_estimates(bases, x_units, mu_star, e, x_eval, n, R, rng, alpha=0.0, ridge=1e-6):
    """Monte Carlo draws of the estimated log-rate at the evaluation points, for every basis.

    ``bases`` maps a name to a basis function ``x -> (len(x), p)``. Each replication draws ``n`` units with
    replacement, simulates their responses from the truth and fits every basis (warm-started at the best-in-class
    coefficients). Returns ``{name: (R, len(x_eval)) array, 'failed': count}``; the draws of one replication share
    the same sample for all bases.
    """
    N = len(x_units)
    offset = np.log(e)
    design = {k: b(x_units) for k, b in bases.items()}
    design_eval = {k: b(x_eval) for k, b in bases.items()}
    start = {k: best_in_class(X, mu_star, offset)[0] for k, X in design.items()}
    out = {k: {"est": np.empty((R, len(x_eval))), "dev": np.empty(R), "pearson": np.empty(R), "failed": 0}
           for k in bases}
    for r in range(R):
        idx = rng.integers(0, N, size=n)
        y = draw_responses(mu_star[idx], alpha, rng)
        for k, X in design.items():
            beta, ok = fit_poisson_glm(X[idx], y, offset[idx], beta0=start[k], ridge=ridge)
            out[k]["failed"] += int(not ok)
            out[k]["est"][r] = design_eval[k] @ beta
            mu_hat = np.maximum(np.exp(X[idx] @ beta + offset[idx]), 1e-12)
            out[k]["dev"][r] = unit_deviance(y, mu_hat).sum()
            out[k]["pearson"][r] = (((y - mu_hat) ** 2) / mu_hat).sum()
    return out


def select_complexity(sim, params: dict[str, int], phi_from: str, n: int, quasi: bool = True) -> np.ndarray:
    """Per replication, the basis name minimising ``deviance / phi + 2 p``.

    With ``quasi=False`` this is the Poisson AIC (``phi = 1``). With ``quasi=True``, ``phi`` is the Pearson
    dispersion of the basis ``phi_from`` (the richest one) in that replication, floored at 1, so the criterion adapts
    to overdispersion (quasi-AIC). Returns an array of basis names, one per replication. ``params`` maps a basis name
    to its number of parameters.
    """
    names = list(params)
    p = np.array([params[k] for k in names], dtype=float)
    phi = np.maximum(sim[phi_from]["pearson"] / (n - params[phi_from]), 1.0) if quasi else np.ones(len(sim[phi_from]["dev"]))
    dev = np.column_stack([sim[k]["dev"] for k in names])
    crit = dev / phi[:, None] + 2.0 * p[None, :]
    return np.array(names)[crit.argmin(axis=1)]


def bias_variance(est: np.ndarray, g_eval: np.ndarray) -> dict[str, np.ndarray]:
    """Pointwise squared bias, variance and mean squared error of the draws, with Monte Carlo standard errors.

    ``est`` has shape ``(R, G)``. The variance is unbiased (ddof = 1), and the squared bias is the squared gap of the
    Monte Carlo mean to the truth, corrected for the noise of that mean (``var / R``), so it is unbiased too.
    """
    R = est.shape[0]
    mean = est.mean(axis=0)
    var = est.var(axis=0, ddof=1)
    bias = mean - g_eval
    bias2 = bias ** 2 - var / R
    mse_direct = ((est - g_eval) ** 2).mean(axis=0)
    return {
        "bias": bias, "bias2": bias2, "var": var, "mse": mse_direct,
        "se_var": var * np.sqrt(2.0 / (R - 1)),
        "se_bias": np.sqrt(var / R),
    }

"""Inference in the Poisson GLM under overdispersion (project step 9).

For ``Y_i ~ P(mu_i)`` with ``mu_i = exp(x_i' beta + log e_i)`` the maximum-likelihood estimate has the naive covariance
``A^-1`` with ``A = X' diag(mu) X`` (the inverse Fisher information). If the variance is ``mu (1 + alpha mu)`` instead
of ``mu`` (overdispersion), the estimate stays consistent but ``A^-1`` is too small. Four corrections are compared:

* quasi-Poisson: ``phi A^-1`` with the Pearson dispersion ``phi = sum (y - mu)^2 / mu / (n - p)``;
* robust (sandwich, HC1): ``A^-1 B A^-1`` with ``B = X' diag((y - mu)^2) X``, times ``n / (n - p)``;
* cluster-robust: the same with the scores summed within groups (units of one station are dependent);
* parametric bootstrap: responses simulated from the fitted model with a negative-binomial noise of dispersion
  ``alpha_hat``, the GLM refitted, percentile intervals.

``simulate_coverage`` measures by Monte Carlo the actual coverage of the nominal 95% Wald intervals of the first three
(and of the bootstrap) in an oracle world with known coefficients.
"""
from __future__ import annotations

import numpy as np
from scipy import optimize, special, stats

from .risk import draw_responses, fit_poisson_glm

Z975 = float(stats.norm.ppf(0.975))


# ----------------------------------------------------------------------------- covariances
def _fisher(X, mu):
    return (X * mu[:, None]).T @ X


def naive_cov(X, mu):
    """Inverse Fisher information ``(X' diag(mu) X)^-1``."""
    return np.linalg.inv(_fisher(X, mu))


def pearson_dispersion(y, mu, n_params: int) -> float:
    """Pearson dispersion statistic ``sum (y - mu)^2 / mu / (n - p)`` (1 under the Poisson model)."""
    return float(np.sum((y - mu) ** 2 / mu) / (len(y) - n_params))


def robust_cov(X, y, mu, hc1: bool = True):
    """Sandwich covariance ``A^-1 B A^-1`` with ``B = X' diag((y - mu)^2) X`` (times ``n/(n-p)`` for HC1)."""
    n, p = X.shape
    Ainv = np.linalg.inv(_fisher(X, mu))
    B = (X * ((y - mu) ** 2)[:, None]).T @ X
    cov = Ainv @ B @ Ainv
    return cov * (n / (n - p)) if hc1 else cov


def cluster_cov(X, y, mu, groups):
    """Cluster-robust covariance: ``A^-1 (sum_g s_g s_g') A^-1`` with ``s_g = sum_{i in g} x_i (y_i - mu_i)``,
    times ``G/(G-1) (n-1)/(n-p)`` (the default small-sample correction of ``statsmodels``)."""
    n, p = X.shape
    groups = np.asarray(groups)
    _, inv = np.unique(groups, return_inverse=True)
    G = inv.max() + 1
    scores = X * (y - mu)[:, None]
    S = np.zeros((G, p))
    np.add.at(S, inv, scores)
    Ainv = np.linalg.inv(_fisher(X, mu))
    return Ainv @ (S.T @ S) @ Ainv * (G / (G - 1)) * ((n - 1) / (n - p))


def wald_interval(beta, cov, level: float = 0.95):
    """Wald interval ``beta +- z * sqrt(diag(cov))``. Returns ``(lower, upper)``."""
    z = stats.norm.ppf(0.5 + level / 2)
    se = np.sqrt(np.diag(cov)) if cov.ndim == 2 else np.sqrt(cov)
    return beta - z * se, beta + z * se


def wald_block_test(beta, cov, idx):
    """Wald chi-squared test that the coefficients ``idx`` are zero. Returns ``(statistic, df, p-value)``."""
    b = beta[idx]
    stat = float(b @ np.linalg.solve(cov[np.ix_(idx, idx)], b))
    return stat, len(idx), float(stats.chi2.sf(stat, len(idx)))


# ----------------------------------------------------------------------------- likelihoods and the negative-binomial GLM
def poisson_loglik(y, mu) -> float:
    """Poisson log-likelihood ``sum [y log mu - mu - log y!]``."""
    return float(np.sum(y * np.log(mu) - mu - special.gammaln(y + 1.0)))


def nb_loglik(y, mu, alpha: float) -> float:
    """Negative-binomial (NB2) log-likelihood, ``Var Y = mu + alpha mu^2``."""
    r = 1.0 / alpha
    return float(np.sum(special.gammaln(y + r) - special.gammaln(r) - special.gammaln(y + 1.0)
                        + r * np.log(r / (r + mu)) + y * np.log(mu / (r + mu))))


def fit_nb_glm(X, y, offset, alpha: float, beta0=None, max_iter=60, tol=1e-10):
    """NB2 regression with log link and offset for a fixed dispersion ``alpha`` (Fisher scoring, step halving).

    Returns ``(beta, converged, cov)`` where ``cov = (X' W X)^-1`` with ``W = mu / (1 + alpha mu)`` is the inverse Fisher
    information of ``beta``.
    """
    X = np.asarray(X, dtype=float)
    p = X.shape[1]
    if beta0 is None:
        beta = np.zeros(p)
        beta[0] = np.log(max(y.sum(), 1e-12) / np.exp(offset).sum())
    else:
        beta = np.array(beta0, dtype=float)
    ll = nb_loglik(y, np.exp(np.clip(X @ beta + offset, -50, 50)), alpha)
    converged = False
    for _ in range(max_iter):
        eta = X @ beta + offset
        mu = np.exp(np.clip(eta, -50, 50))
        w = mu / (1.0 + alpha * mu)
        z = eta - offset + (y - mu) / mu
        new = np.linalg.solve((X * w[:, None]).T @ X + 1e-12 * np.eye(p), (X * w[:, None]).T @ z)
        step = 1.0
        while True:
            cand = beta + step * (new - beta)
            ll_new = nb_loglik(y, np.exp(np.clip(X @ cand + offset, -50, 50)), alpha)
            if ll_new >= ll - 1e-9 * abs(ll) or step < 1e-4:
                break
            step /= 2
        gap = abs(ll_new - ll)
        beta, ll = cand, ll_new
        if gap <= tol * max(abs(ll), 1.0):
            converged = True
            break
    mu = np.exp(np.clip(X @ beta + offset, -50, 50))
    w = mu / (1.0 + alpha * mu)
    return beta, converged, np.linalg.inv((X * w[:, None]).T @ X + 1e-10 * np.eye(p))


def fit_nb_mle(X, y, offset, beta0=None, bounds=(1e-3, 20.0)):
    """Maximum likelihood for the NB2 regression with unknown ``alpha``, by profiling ``alpha`` (bounded search on
    ``log alpha``; ``beta`` is refitted, warm-started, for every candidate). Returns ``(beta, alpha, loglik, cov)``."""
    state = {"beta": beta0}

    def neg_profile(log_alpha):
        a = float(np.exp(log_alpha))
        beta, _, _ = fit_nb_glm(X, y, offset, a, beta0=state["beta"])
        state["beta"] = beta
        return -nb_loglik(y, np.exp(np.clip(X @ beta + offset, -50, 50)), a)

    res = optimize.minimize_scalar(neg_profile, bounds=tuple(np.log(bounds)), method="bounded", options={"xatol": 1e-4})
    alpha = float(np.exp(res.x))
    beta, ok, cov = fit_nb_glm(X, y, offset, alpha, beta0=state["beta"])
    return beta, alpha, nb_loglik(y, np.exp(np.clip(X @ beta + offset, -50, 50)), alpha), cov


# ----------------------------------------------------------------------------- bootstrap
def parametric_bootstrap_ci(X, offset, beta_hat, alpha_hat: float, B: int, rng, level: float = 0.95):
    """Percentile intervals of the coefficients by parametric bootstrap.

    Responses are drawn at the fitted means (Poisson if ``alpha_hat = 0``, else negative binomial with that
    dispersion), the GLM is refitted ``B`` times (warm-started) and the ``(1 - level)/2`` and ``(1 + level)/2``
    quantiles of the refitted coefficients are returned as ``(lower, upper)``.
    """
    mu_hat = np.exp(X @ beta_hat + offset)
    draws = np.empty((B, X.shape[1]))
    for b in range(B):
        y_b = draw_responses(mu_hat, alpha_hat, rng)
        draws[b], _ = fit_poisson_glm(X, y_b, offset, beta0=beta_hat, ridge=1e-9)
    return tuple(np.quantile(draws, [(1 - level) / 2, (1 + level) / 2], axis=0))


# ----------------------------------------------------------------------------- Monte Carlo
METHODS = ["naive Poisson", "quasi-Poisson", "robust (HC1)"]
_STATE: dict = {}


def _alpha_moment(y, mu) -> float:
    return float(max(0.0, np.sum((y - mu) ** 2 - mu) / np.sum(mu ** 2)))


def _replicate(task):
    rng, do_boot = task
    Xs, beta_star, e = _STATE["Xs"], _STATE["beta_star"], _STATE["e"]
    n, alpha, B = _STATE["n"], _STATE["alpha"], _STATE["B"]
    N, p = Xs.shape
    off_all = np.log(e)
    mu_all = np.exp(Xs @ beta_star + off_all)
    idx = rng.integers(0, N, size=n)
    X, off = Xs[idx], off_all[idx]
    y = draw_responses(mu_all[idx], alpha, rng)
    beta, ok = fit_poisson_glm(X, y, off, beta0=beta_star, ridge=1e-9)
    mu = np.exp(X @ beta + off)
    phi = pearson_dispersion(y, mu, p)
    cov_naive = naive_cov(X, mu)
    covs = {"naive Poisson": cov_naive, "quasi-Poisson": cov_naive * phi, "robust (HC1)": robust_cov(X, y, mu)}
    out = {"beta": beta, "phi": phi, "failed": float(not ok)}
    for m, cov in covs.items():
        lo, hi = wald_interval(beta, cov)
        out[m] = (np.sqrt(np.diag(cov)), (lo <= beta_star) & (beta_star <= hi), hi - lo)
    if do_boot:
        lo, hi = parametric_bootstrap_ci(X, off, beta, _alpha_moment(y, mu), B, rng)
        out["parametric bootstrap"] = ((hi - lo) / (2 * Z975), (lo <= beta_star) & (beta_star <= hi), hi - lo)
    return out


def simulate_coverage(Xs, beta_star, e, n, R, rng, alpha=0.0, R_boot=0, B=199, n_jobs=1):
    """Actual coverage of nominal 95% intervals for every coefficient.

    Each replication draws ``n`` rows with replacement, simulates responses from the oracle (Poisson, or negative
    binomial with dispersion ``alpha``) and fits the GLM. The first ``R_boot`` replications also compute parametric
    bootstrap intervals (``B`` refits each). ``rng`` spawns one child generator per replication, so the result does not
    depend on ``n_jobs``.

    Returns ``{'beta': (R, p), 'phi': (R,), 'failed': (R,), method: {'se': (R_m, p), 'cover': (R_m, p),
    'width': (R_m, p)}}`` where ``R_m`` is ``R`` (``R_boot`` for the bootstrap).
    """
    _STATE.update(Xs=Xs, beta_star=beta_star, e=e, n=n, alpha=alpha, B=B)
    tasks = [(c, r < R_boot) for r, c in enumerate(rng.spawn(R))]
    if n_jobs == 1:
        rows = [_replicate(t) for t in tasks]
    else:
        import multiprocessing as mp
        with mp.get_context("fork").Pool(n_jobs) as pool:
            rows = pool.map(_replicate, tasks, chunksize=1)
    res = {"beta": np.array([r["beta"] for r in rows]), "phi": np.array([r["phi"] for r in rows]),
           "failed": np.array([r["failed"] for r in rows])}
    for m in METHODS + (["parametric bootstrap"] if R_boot else []):
        sel = [r[m] for r in rows if m in r]
        res[m] = {k: np.array([s[i] for s in sel]) for i, k in enumerate(("se", "cover", "width"))}
    return res

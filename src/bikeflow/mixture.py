"""Mixtures of log-normals, EM, and the total quantity of a period (project step 11).

Amounts
-------
A trip duration ``X`` is modelled as a mixture of ``K`` log-normals: ``log X`` is a mixture of ``K`` normals with weights
``pi_k``, means ``mu_k`` and standard deviations ``sigma_k``. :func:`em_lognormal_mixture` fits it by EM (weighted, so that
repeated values can be collapsed) and records the log-likelihood at every iteration: EM increases it at each step.

Total of a period
-----------------
For a period with ``N`` events, the total is ``S = X_1 + ... + X_N``. Three models of the count ``N`` are used, all
conditionally Poisson ``N | lambda ~ P(lambda)`` with a random rate ``lambda``:

* ``'poisson'``: ``lambda = M`` (the sum of the unit means): units independent, no overdispersion;
* ``'nb'``: ``lambda = sum_i mu_i G_i`` with ``G_i ~ Gamma(mean 1, var alpha)`` independent: negative-binomial units;
  the sum is replaced by a gamma of the same mean ``M`` and variance ``alpha sum_i mu_i^2`` (checked against the exact
  sum by :func:`counts_exact_units`);
* ``'nb+day'``: the same times one common gamma factor ``G_day`` with mean 1 and variance ``tau`` (a day effect shared by
  all stations, such as the weather).

``S`` is then simulated exactly (``N`` amounts are drawn) by :func:`total_exact`, or, when ``N`` is large, by the normal
approximation :func:`total_normal` of a sum of ``N`` independent amounts.
"""
from __future__ import annotations

import numpy as np

FREQUENCY_MODELS = ["poisson", "nb", "nb+day"]


# ----------------------------------------------------------------------------- EM
def _log_densities(y, pi, mu, sigma):
    """``(n, K)`` array of ``log pi_k + log N(y | mu_k, sigma_k)``."""
    z = (y[:, None] - mu[None, :]) / sigma[None, :]
    return np.log(pi)[None, :] - 0.5 * np.log(2 * np.pi) - np.log(sigma)[None, :] - 0.5 * z ** 2


def mixture_loglik(y, pi, mu, sigma, weights=None) -> float:
    """Log-likelihood of ``y`` (the logs of the amounts) under a normal mixture."""
    ld = _log_densities(np.asarray(y, dtype=float), np.asarray(pi), np.asarray(mu), np.asarray(sigma))
    m = ld.max(axis=1)
    ll = m + np.log(np.exp(ld - m[:, None]).sum(axis=1))
    return float(ll.sum() if weights is None else (np.asarray(weights) * ll).sum())


def em_lognormal_mixture(y, K, weights=None, max_iter=500, tol=1e-10, init=None, min_sigma=1e-4):
    """EM for a mixture of ``K`` normals on ``y = log(amount)``, optionally with observation weights (counts).

    Initial values: quantile-spaced means, a common standard deviation and equal weights (or ``init = (pi, mu, sigma)``).
    Returns ``dict(pi, mu, sigma, loglik (history, one value per iteration, the first before any update), n_iter)``.
    The history is non-decreasing (a property of EM, checked in the tests).
    """
    y = np.asarray(y, dtype=float)
    w = np.ones_like(y) if weights is None else np.asarray(weights, dtype=float)
    W = w.sum()
    if init is None:
        order = np.argsort(y)
        cw = np.cumsum(w[order]) / W
        mu = np.array([y[order][np.searchsorted(cw, (k + 0.5) / K)] for k in range(K)])
        mean = (w * y).sum() / W
        sd = np.sqrt((w * (y - mean) ** 2).sum() / W)
        sigma = np.full(K, sd / max(K, 1) + 1e-3)
        pi = np.full(K, 1.0 / K)
    else:
        pi, mu, sigma = (np.array(a, dtype=float) for a in init)
    history = [mixture_loglik(y, pi, mu, sigma, w)]
    n_iter = 0
    for n_iter in range(1, max_iter + 1):
        ld = _log_densities(y, pi, mu, sigma)
        m = ld.max(axis=1, keepdims=True)
        r = np.exp(ld - m)
        r /= r.sum(axis=1, keepdims=True)
        rw = r * w[:, None]
        nk = rw.sum(axis=0)
        pi = nk / W
        mu = (rw * y[:, None]).sum(axis=0) / nk
        sigma = np.sqrt(np.maximum((rw * (y[:, None] - mu[None, :]) ** 2).sum(axis=0) / nk, min_sigma ** 2))
        history.append(mixture_loglik(y, pi, mu, sigma, w))
        if abs(history[-1] - history[-2]) < tol * abs(history[-1]):
            break
    order = np.argsort(mu)
    return {"pi": pi[order], "mu": mu[order], "sigma": sigma[order], "loglik": np.array(history), "n_iter": n_iter}


def mixture_bic(loglik: float, K: int, n: float) -> float:
    """BIC ``-2 loglik + (3K - 1) log n`` of a ``K``-component normal mixture."""
    return -2.0 * loglik + (3 * K - 1) * np.log(n)


def lognormal_mixture_moments(pi, mu, sigma):
    """Mean and variance of the amount ``X = exp(Y)`` for the mixture."""
    pi, mu, sigma = np.asarray(pi), np.asarray(mu), np.asarray(sigma)
    m1 = float((pi * np.exp(mu + sigma ** 2 / 2)).sum())
    m2 = float((pi * np.exp(2 * mu + 2 * sigma ** 2)).sum())
    return m1, m2 - m1 ** 2


def mixture_survival(x, pi, mu, sigma):
    """``P(X > x)`` for the log-normal mixture."""
    from scipy import stats
    x = np.atleast_1d(np.asarray(x, dtype=float))
    return np.array([float(sum(p * stats.norm.sf((np.log(v) - m) / s) for p, m, s in zip(pi, mu, sigma))) for v in x])


# ----------------------------------------------------------------------------- counts
def sample_counts(model: str, rng, R: int, M: float, S2: float, alpha: float = 0.0, tau: float = 0.0):
    """``R`` draws of the number of events ``N`` of one period.

    ``M`` is the expected number of events, ``S2 = sum_i mu_i^2``, ``alpha`` the dispersion of a unit and ``tau`` the
    variance of the common day factor. See the module docstring for the three models."""
    if model == "poisson":
        lam = np.full(R, M)
    else:
        v = alpha * S2
        lam = rng.gamma(M ** 2 / v, v / M, size=R)
        if model == "nb+day" and tau > 0:
            lam = lam * rng.gamma(1.0 / tau, tau, size=R)
        elif model not in ("nb", "nb+day"):
            raise ValueError(model)
    return rng.poisson(lam)


def counts_exact_units(rng, R: int, mu_units, alpha: float, tau: float = 0.0):
    """Exact reference for ``'nb'`` / ``'nb+day'``: every unit has its own gamma factor, ``N | rates ~ Poisson(sum_i
    lambda_i)`` (a sum of independent Poissons). Used to check the gamma approximation of the sum."""
    mu_units = np.asarray(mu_units, dtype=float)
    out = np.empty(R, dtype=np.int64)
    for r in range(R):
        lam = (mu_units * rng.gamma(1.0 / alpha, alpha, size=len(mu_units))).sum()
        if tau > 0:
            lam *= rng.gamma(1.0 / tau, tau)
        out[r] = rng.poisson(lam)
    return out


def total_moments(model: str, M: float, S2: float, alpha: float, tau: float, pi, mu, sigma):
    """Exact mean and variance of ``S`` for the three models: ``E S = E N m`` and
    ``Var S = E N v + Var N m^2`` with ``m, v`` the mean and variance of one amount."""
    m, v = lognormal_mixture_moments(pi, mu, sigma)
    if model == "poisson":
        var_n = M
    else:
        var_lam = alpha * S2 if model == "nb" else (1 + tau) * (M ** 2 + alpha * S2) - M ** 2
        var_n = M + var_lam
    return M * m, M * v + var_n * m ** 2


# ----------------------------------------------------------------------------- totals
def total_exact(rng, counts, pi, mu, sigma):
    """Exact total ``S`` of each period: the ``N`` amounts are drawn (component counts by multinomial, then
    log-normal draws)."""
    pi = np.asarray(pi, dtype=float)
    out = np.empty(len(counts))
    for i, n in enumerate(counts):
        nk = rng.multinomial(int(n), pi)
        s = 0.0
        for k, c in enumerate(nk):
            if c:
                s += np.exp(mu[k] + sigma[k] * rng.standard_normal(c)).sum()
        out[i] = s
    return out


def total_normal(rng, counts, pi, mu, sigma):
    """Normal approximation of the total of ``N`` independent amounts: ``N(N m, N v)``."""
    m, v = lognormal_mixture_moments(pi, mu, sigma)
    counts = np.asarray(counts, dtype=float)
    return counts * m + np.sqrt(counts * v) * rng.standard_normal(len(counts))


def tail_summary(s, level: float = 0.995, B: int = 200, rng=None):
    """Mean, quantile and expected shortfall (mean beyond the quantile) of the draws ``s`` with Monte Carlo standard
    errors (mean: ``sd/sqrt(R)``; quantile and shortfall: bootstrap of the draws)."""
    s = np.asarray(s, dtype=float)
    rng = np.random.default_rng() if rng is None else rng
    q = float(np.quantile(s, level))
    es = float(s[s >= q].mean())
    qb, eb = np.empty(B), np.empty(B)
    for b in range(B):
        sb = s[rng.integers(0, len(s), len(s))]
        qb[b] = np.quantile(sb, level)
        eb[b] = sb[sb >= qb[b]].mean()
    return {"mean": float(s.mean()), "se_mean": float(s.std(ddof=1) / np.sqrt(len(s))), "sd": float(s.std(ddof=1)),
            "quantile": q, "se_quantile": float(qb.std(ddof=1)), "shortfall": es, "se_shortfall": float(eb.std(ddof=1))}


# ----------------------------------------------------------------------------- totals of many periods (parallel)
_STATE: dict = {}


def _chunk(task):
    rng, counts = task
    return total_exact(rng, counts, _STATE["pi"], _STATE["mu"], _STATE["sigma"])


def simulate_totals(model: str, M: float, S2: float, alpha: float, tau: float, pi, mu, sigma, R: int, rng,
                    exact: bool = True, n_jobs: int = 1, chunk: int = 2000):
    """``R`` periods: the counts of ``model`` and the totals ``S``, exact (every amount drawn, in parallel chunks) or by the
    normal approximation. One child generator per chunk, so the result does not depend on ``n_jobs``.
    Returns ``(counts, totals)``."""
    rng_counts, rng_totals = rng.spawn(2)
    counts = sample_counts(model, rng_counts, R, M, S2, alpha, tau)
    if not exact:
        return counts, total_normal(rng_totals, counts, pi, mu, sigma)
    _STATE.update(pi=np.asarray(pi, dtype=float), mu=np.asarray(mu, dtype=float), sigma=np.asarray(sigma, dtype=float))
    n_chunks = int(np.ceil(R / chunk))
    tasks = [(c, counts[i * chunk:(i + 1) * chunk]) for i, c in enumerate(rng_totals.spawn(n_chunks))]
    if n_jobs == 1:
        parts = [_chunk(t) for t in tasks]
    else:
        import multiprocessing as mp
        with mp.get_context("fork").Pool(n_jobs) as pool:
            parts = pool.map(_chunk, tasks, chunksize=1)
    return counts, np.concatenate(parts)


# ----------------------------------------------------------------------------- parameter uncertainty (bootstrap by day)
_BOOT: dict = {}


def _boot_worker(task):
    """One bootstrap replication of every parameter of the period model.

    Days are resampled with replacement within each day of the week (so that the weekday mix is kept), a replication with
    no ordinary Monday (only the holiday, which the GLM cannot separate from "Monday") is redrawn. Then the Poisson GLM
    and the negative-binomial dispersion are refitted on the resampled units, the day factor variance ``tau`` is
    re-estimated from the resampled days, the mixture of amounts is refitted by EM on the resampled amounts, and the
    Wednesday profile (``M``, ``sum mu^2``) is recomputed.
    """
    from . import glm as glm_mod
    from . import risk
    rng = task
    B = _BOOT
    while True:
        chosen = np.concatenate([rng.choice(d, size=len(d), replace=True) for d in B["strata"]])
        if np.isin(chosen, B["ordinary_mondays"]).any():
            break
    idx = np.concatenate([B["unit_idx"][d] for d in chosen])
    Xs, y, off = B["Xs"], B["y"], B["off"]
    beta, _ = risk.fit_poisson_glm(Xs[idx], y[idx], off[idx], beta0=B["beta"], ridge=1e-9)
    _, alpha, _, _ = glm_mod.fit_nb_mle(Xs[idx], y[idx], off[idx], beta0=beta)
    mu_all = np.exp(Xs @ beta + off)
    wed = mu_all.reshape(B["shape"])[:, B["wed_days"] - 1, :]
    prof = wed.mean(axis=1).ravel()
    tau = day_factor_variance(y, mu_all, B["day"], chosen, alpha)
    counts = np.bincount(chosen, minlength=B["n_days"] + 1)[1:]
    weights = counts @ B["day_hist"]
    keep = weights > 0
    fit = em_lognormal_mixture(B["y_values"][keep], len(B["pi"]), weights=weights[keep], max_iter=100,
                               init=(B["pi"], B["mu"], B["sigma"]))
    return {"M": float(prof.sum()), "S2": float((prof ** 2).sum()), "alpha": float(alpha), "tau": float(tau),
            "pi": fit["pi"], "mu": fit["mu"], "sigma": fit["sigma"]}


def day_factor_variance(y, mu, day, days, alpha: float) -> float:
    """Variance ``tau`` of the common day factor: the variance over the days of ``N_d / M_d`` (observed over expected
    events) minus the part due to independent units, ``sum mu (1 + alpha mu) / M_d^2``; floored at 0. ``days`` may repeat."""
    ratios, noise = [], []
    for d in days:
        m = day == d
        Md = mu[m].sum()
        ratios.append(y[m].sum() / Md)
        noise.append((mu[m] * (1 + alpha * mu[m])).sum() / Md ** 2)
    return float(max(0.0, np.var(ratios, ddof=1) - np.mean(noise)))


def bootstrap_period_parameters(state: dict, B: int, rng, n_jobs: int = 1):
    """``B`` bootstrap replications of the parameters of the period model (see ``_boot_worker`` for the content of
    ``state``). One child generator per replication; the result does not depend on ``n_jobs``."""
    _BOOT.clear()
    _BOOT.update(state)
    children = rng.spawn(B)
    if n_jobs == 1:
        return [_boot_worker(c) for c in children]
    import multiprocessing as mp
    with mp.get_context("fork").Pool(n_jobs) as pool:
        return pool.map(_boot_worker, children, chunksize=1)

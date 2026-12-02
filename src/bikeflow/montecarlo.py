"""Monte Carlo experiments on the estimators of step 2 (project step 3).

Every function takes an explicit ``numpy.random.Generator`` so that each experiment owns one seeded
stream. Simulations are vectorised over blocks of replications, sized to bound memory.

Reference worlds
----------------
Poisson world : Y_i ~ Poisson(lam * e_i), exposures drawn with replacement from the real ones.
NB world      : Y_i | G_i ~ Poisson(lam * e_i * G_i), G_i ~ Gamma(mean 1, variance alpha).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import estimation as est

_MAX_BLOCK_ELEMS = 4_000_000  # cap on the size of one (r, n) array


def _block_rows(n: int) -> int:
    return max(1, _MAX_BLOCK_ELEMS // n)


def summarize_mc(estimates, truth: float) -> pd.Series:
    """Bias, variance and MSE of an estimator, each with its Monte Carlo standard error.

    * bias    : mean(est) - truth,           se = sd / sqrt(R)
    * variance: sample variance,             se from the sample fourth moment
    * MSE     : mean((est - truth)^2),       se = sd((est - truth)^2) / sqrt(R)
    """
    x = np.asarray(estimates, dtype=float)
    x = x[np.isfinite(x)]
    R = len(x)
    var = x.var(ddof=1)
    m4 = np.mean((x - x.mean()) ** 4)
    se_var = np.sqrt(max(m4 - var**2 * (R - 3) / (R - 1), 0.0) / R)
    sq = (x - truth) ** 2
    return pd.Series({
        "R": R,
        "bias": x.mean() - truth,
        "se_bias": np.sqrt(var / R),
        "variance": var,
        "se_variance": se_var,
        "mse": sq.mean(),
        "se_mse": sq.std(ddof=1) / np.sqrt(R),
    })


def standardize(estimates, truth: float, sd) -> np.ndarray:
    """(estimate - truth) / sd, for QQ-plots against the standard normal."""
    return (np.asarray(estimates) - truth) / np.asarray(sd)


# --------------------------------------------------------------------------- Poisson world
def simulate_poisson(lam: float, expo_ref, n: int, R: int, rng: np.random.Generator) -> pd.DataFrame:
    """Monte Carlo #1, Poisson world: R datasets of size n.

    Columns: ``mle`` (T/E), ``mom_b`` (mean of y_i/e_i), ``crb`` (Cramer-Rao bound lam/sum(e), which
    depends on the exposures drawn) and ``sum_e``.
    """
    expo_ref = np.asarray(expo_ref, dtype=float)
    out = {k: np.empty(R) for k in ("mle", "mom_b", "crb", "sum_e")}
    step = _block_rows(n)
    for d in range(0, R, step):
        r = min(step, R - d)
        e = rng.choice(expo_ref, size=(r, n), replace=True)
        y = rng.poisson(lam * e)
        sum_e = e.sum(axis=1)
        sl = slice(d, d + r)
        out["mle"][sl] = y.sum(axis=1) / sum_e
        out["mom_b"][sl] = (y / e).mean(axis=1)
        out["crb"][sl] = lam / sum_e
        out["sum_e"][sl] = sum_e
    return pd.DataFrame(out)


def gamma_posterior_mean(t: np.ndarray, sum_e: np.ndarray, a: float, b: float) -> np.ndarray:
    """Bayes estimator of lam under a Gamma(shape a, rate b) prior: (a + T) / (b + E)."""
    return (a + t) / (b + sum_e)


def simulate_risk_curves(lams, expo_ref, n: int, R: int, rng: np.random.Generator,
                         prior: tuple[float, float], lam0: float) -> pd.DataFrame:
    """Squared-error risk of four estimators of lam, for each true lam in ``lams`` (Poisson world).

    Estimators: MLE T/E; mean of unit rates; Bayes posterior mean under Gamma(prior); the constant lam0.
    Returns one row per true lam with the risks and their Monte Carlo standard errors.
    """
    a, b = prior
    expo_ref = np.asarray(expo_ref, dtype=float)
    rows = []
    for lam in lams:
        df = simulate_poisson(lam, expo_ref, n, R, rng)
        t = df["mle"].to_numpy() * df["sum_e"].to_numpy()
        ests = {
            "mle": df["mle"].to_numpy(),
            "mean_rate": df["mom_b"].to_numpy(),
            "bayes": gamma_posterior_mean(t, df["sum_e"].to_numpy(), a, b),
            "constant": np.full(R, lam0),
        }
        row = {"lam": lam}
        for k, v in ests.items():
            sq = (v - lam) ** 2
            row[f"risk_{k}"] = sq.mean()
            row[f"se_{k}"] = sq.std(ddof=1) / np.sqrt(R) if k != "constant" else 0.0
        rows.append(row)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- negative binomial world
def simulate_nb(lam: float, alpha: float, expo_ref, n: int, R: int, rng: np.random.Generator,
                with_mle: bool = True) -> pd.DataFrame:
    """Monte Carlo #1, NB world: moment estimators (vectorised) and MLE (one optimisation per replicate).

    Columns: ``lam_mom``, ``alpha_mom``, ``lam_mle``, ``alpha_mle``, ``converged``.
    """
    expo_ref = np.asarray(expo_ref, dtype=float)
    cols = ("lam_mom", "alpha_mom", "lam_mle", "alpha_mle")
    out = {k: np.full(R, np.nan) for k in cols}
    out["converged"] = np.zeros(R, dtype=bool)
    step = _block_rows(n)
    for d in range(0, R, step):
        r = min(step, R - d)
        e = rng.choice(expo_ref, size=(r, n), replace=True)
        g = rng.gamma(1.0 / alpha, alpha, size=(r, n))
        y = rng.poisson(lam * e * g)
        lam_hat = y.sum(axis=1) / e.sum(axis=1)
        mu = lam_hat[:, None] * e
        out["lam_mom"][d:d + r] = lam_hat
        out["alpha_mom"][d:d + r] = (((y - mu) ** 2 - mu).sum(axis=1)) / (mu**2).sum(axis=1)
        if with_mle:
            for j in range(r):
                lam_m, alpha_m, ok = est.nb_mle_point(y[j], e[j])
                out["lam_mle"][d + j], out["alpha_mle"][d + j], out["converged"][d + j] = lam_m, alpha_m, ok
    return pd.DataFrame(out)

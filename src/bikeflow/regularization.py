"""Penalised Poisson regression: ridge, lasso, and the choice of the penalty (project step 8).

Objective
---------
For coefficients ``beta`` (the first one, the intercept, is never penalised), unit offsets ``log e_i`` and counts
``y_i``::

    f(beta) = (1/n) sum_i [ mu_i - y_i * eta_i ]  +  lam * [ (1 - a)/2 * ||beta_1:||^2 + a * ||beta_1:||_1 ],

with ``eta = X beta + offset`` and ``mu = exp(eta)``: the negative Poisson log-likelihood per unit (up to a constant)
plus an elastic-net penalty. ``a = 0`` is ridge, ``a = 1`` is lasso. This is the normalisation of
``statsmodels.GLM.fit_regularized``; scikit-learn's ``PoissonRegressor`` divides by the total exposure instead of
``n``, which gives ``alpha = lam * n / sum(e)`` for ridge.

MAP reading: a Gaussian prior ``N(0, tau^2)`` on every non-intercept coefficient gives ridge with ``lam = 1/(n tau^2)``;
a Laplace prior of scale ``b`` gives the lasso with ``lam = 1/(n b)``.

Solver
------
Proximal Newton: at each iterate the log-likelihood is replaced by its quadratic model, which is a weighted least
squares problem (weights ``mu``, working response ``z = eta - offset + (y - mu)/mu``). The penalised quadratic is
minimised by scikit-learn's coordinate descent (ridge: by one linear solve), and a backtracking line search guarantees
descent of the true objective. Paths over a decreasing grid of ``lam`` are warm-started.
"""
from __future__ import annotations

import numpy as np
from sklearn.linear_model import ElasticNet

from .risk import draw_responses, excess_deviance, fit_poisson_glm, unit_deviance

_ETA_MAX = 30.0


# ----------------------------------------------------------------------------- basics
def standardize_columns(X, scale=None):
    """Scale every column but the first (the intercept) to unit standard deviation. Returns ``(Xs, scale)``."""
    X = np.asarray(X, dtype=float)
    if scale is None:
        scale = X[:, 1:].std(axis=0)
        scale = np.where(scale > 0, scale, 1.0)
    return np.column_stack([X[:, 0], X[:, 1:] / scale]), scale


def orthonormalize_columns(X):
    """Decorrelate the columns but the first (the intercept): centred, uncorrelated, unit-variance contrasts.

    ``Z = Q sqrt(N)`` with ``Xc = Q R`` the QR decomposition of the centred non-intercept columns. The spline and
    indicator columns of a design are strongly correlated, which makes "which coefficient is zero" an ill-posed
    question (a null column is a near-linear combination of the others); on orthonormal contrasts the support is well
    defined. Returns ``(Z, transform)`` with ``Z[:, 1:] = (X[:, 1:] - mean) @ transform``.
    """
    X = np.asarray(X, dtype=float)
    N = len(X)
    mean = X[:, 1:].mean(axis=0)
    Q, R = np.linalg.qr(X[:, 1:] - mean)
    transform = np.linalg.inv(R) * np.sqrt(N)
    return np.column_stack([X[:, 0], Q * np.sqrt(N)]), transform


def kkt_violation(X, y, offset, beta, lam, l1_ratio=1.0, tol=0.0) -> float:
    """Largest violation of the optimality (KKT) conditions of the penalised problem at ``beta``.

    Intercept: gradient zero. Active coefficients: ``g_j + lam [a sign(b_j) + (1 - a) b_j] = 0``. Inactive ones:
    ``|g_j| <= lam a``. A solution is optimal when this is zero (up to solver tolerance).
    """
    n = len(y)
    g = X.T @ (np.exp(np.clip(X @ beta + offset, -_ETA_MAX, _ETA_MAX)) - y) / n
    b = beta[1:]
    act = np.abs(b) > tol
    v = [abs(g[0])]
    if act.any():
        v.append(np.abs(g[1:][act] + lam * (l1_ratio * np.sign(b[act]) + (1 - l1_ratio) * b[act])).max())
    if (~act).any():
        v.append(max(float((np.abs(g[1:][~act]) - lam * l1_ratio).max()), 0.0))
    return float(max(v))


def objective(beta, X, y, offset, lam, l1_ratio=1.0) -> float:
    """Penalised negative log-likelihood per unit (see the module docstring)."""
    eta = np.clip(X @ beta + offset, -_ETA_MAX, _ETA_MAX)
    b = beta[1:]
    pen = lam * (0.5 * (1.0 - l1_ratio) * float(b @ b) + l1_ratio * float(np.abs(b).sum()))
    return float(np.mean(np.exp(eta) - y * eta)) + pen


def fit_elastic_net(X, y, offset, lam, l1_ratio=1.0, beta0=None, tol=1e-7, max_iter=100):
    """Penalised Poisson regression. Returns ``(beta, converged)``.

    ``lam = 0`` is the maximum-likelihood estimate (a tiny ridge keeps it finite).
    """
    X = np.asarray(X, dtype=float)
    n, p = X.shape
    if beta0 is None:
        beta = np.zeros(p)
        beta[0] = np.log(max(y.sum(), 0.5) / np.exp(offset).sum())
    else:
        beta = np.array(beta0, dtype=float)
    if lam <= 0.0:
        lam, l1_ratio = 1e-10, 0.0
    f = objective(beta, X, y, offset, lam, l1_ratio)
    for _ in range(max_iter):
        mu = np.exp(np.clip(X @ beta + offset, -_ETA_MAX, _ETA_MAX))
        if l1_ratio == 0.0:                 # ridge: one linear solve per Newton step
            g = X.T @ (mu - y) / n
            H = (X * mu[:, None]).T @ X / n
            pen = np.full(p, lam); pen[0] = 0.0
            d = np.linalg.solve(H + np.diag(pen) + 1e-12 * np.eye(p), -(g + pen * beta))
        else:                               # penalised weighted least squares by coordinate descent (scikit-learn)
            m = float(mu.mean())
            z = X[:, 1:] @ beta[1:] + beta[0] + (y - mu) / np.maximum(mu, 1e-10)
            model = ElasticNet(alpha=lam / m, l1_ratio=l1_ratio, fit_intercept=True, tol=1e-9, max_iter=5000,
                               warm_start=True)
            model.coef_ = beta[1:].copy()
            model.fit(X[:, 1:], z, sample_weight=mu / m)
            d = np.concatenate([[model.intercept_], model.coef_]) - beta
        t, accepted = 1.0, False
        for _ in range(30):
            new = beta + t * d
            f_new = objective(new, X, y, offset, lam, l1_ratio)
            if f_new <= f + 1e-12 * abs(f):
                accepted = True
                break
            t *= 0.5
        if not accepted:
            return beta, False
        step = np.max(np.abs(new - beta))
        beta, f = new, f_new
        if step < tol:
            return beta, True
    return beta, False


def lambda_max(X, y, offset, l1_ratio=1.0) -> float:
    """Smallest penalty that sets every penalised coefficient to zero (lasso, ``l1_ratio > 0``)."""
    n = len(y)
    b0 = np.log(y.sum() / np.exp(offset).sum())
    mu = np.exp(offset + b0)
    g = X[:, 1:].T @ (mu - y) / n
    return float(np.max(np.abs(g)) / max(l1_ratio, 1e-3))


def lambda_grid(X, y, offset, l1_ratio=1.0, n_lambda=30, ratio=1e-3):
    """Decreasing log-spaced grid from ``lambda_max`` (lasso) down to ``ratio * lambda_max``."""
    return lambda_max(X, y, offset, 1.0) * np.logspace(0.0, np.log10(ratio), n_lambda)


def regularization_path(X, y, offset, lambdas, l1_ratio=1.0):
    """Warm-started fits along a decreasing grid. Returns ``(betas of shape (L, p), all converged)``."""
    betas = np.empty((len(lambdas), X.shape[1]))
    beta, ok_all = None, True
    for k, lam in enumerate(lambdas):
        beta, ok = fit_elastic_net(X, y, offset, lam, l1_ratio, beta0=beta)
        betas[k] = beta
        ok_all &= ok
    return betas, ok_all


# ----------------------------------------------------------------------------- choosing the penalty
def effective_df(X, beta, offset, lam, l1_ratio=1.0, tol=1e-10) -> float:
    """Degrees of freedom: number of non-zero coefficients (lasso, Zou-Hastie-Tibshirani) or the trace of the ridge
    smoother ``tr[(H + lam D)^-1 H]`` with ``H = X' diag(mu) X / n``."""
    if l1_ratio > 0.0:
        return float(np.count_nonzero(np.abs(beta) > tol))
    n, p = X.shape
    mu = np.exp(np.clip(X @ beta + offset, -_ETA_MAX, _ETA_MAX))
    H = (X * mu[:, None]).T @ X / n
    pen = np.full(p, lam); pen[0] = 0.0
    return float(np.trace(np.linalg.solve(H + np.diag(pen) + 1e-12 * np.eye(p), H)))


def information_criteria(X, y, offset, betas, lambdas, l1_ratio=1.0):
    """AIC and BIC along a path: ``deviance + k * df`` with ``k = 2`` and ``log n``. Returns two arrays."""
    n = len(y)
    dev = np.array([unit_deviance(y, np.exp(np.clip(X @ b + offset, -_ETA_MAX, _ETA_MAX))).sum() for b in betas])
    df = np.array([effective_df(X, b, offset, lam, l1_ratio) for b, lam in zip(betas, lambdas)])
    return dev + 2.0 * df, dev + np.log(n) * df, df


def cv_curve(X, y, offset, lambdas, l1_ratio=1.0, k=5, rng=None):
    """K-fold cross-validated Poisson deviance per unit along the path.

    Returns ``(mean over folds, standard error over folds)``; each fold is fitted on the same ``lambdas``.
    """
    rng = np.random.default_rng() if rng is None else rng
    n = len(y)
    folds = rng.permutation(n) % k
    scores = np.empty((k, len(lambdas)))
    for f in range(k):
        tr, te = folds != f, folds == f
        betas, _ = regularization_path(X[tr], y[tr], offset[tr], lambdas, l1_ratio)
        for i, b in enumerate(betas):
            scores[f, i] = unit_deviance(y[te], np.exp(np.clip(X[te] @ b + offset[te], -_ETA_MAX, _ETA_MAX))).mean()
    return scores.mean(axis=0), scores.std(axis=0, ddof=1) / np.sqrt(k)


def select_index(criterion: str, lambdas, cv=None, aic=None, bic=None) -> int:
    """Index in the path chosen by ``'CV'`` (minimum), ``'CV-1se'`` (largest penalty within one standard error of
    the minimum), ``'AIC'`` or ``'BIC'``."""
    if criterion == "AIC":
        return int(np.argmin(aic))
    if criterion == "BIC":
        return int(np.argmin(bic))
    mean, se = cv
    i = int(np.argmin(mean))
    if criterion == "CV":
        return i
    if criterion == "CV-1se":
        ok = np.where(mean <= mean[i] + se[i])[0]
        return int(ok.min())                 # the grid is decreasing: smallest index = largest penalty
    raise ValueError(criterion)


# ----------------------------------------------------------------------------- sparse oracle and Monte Carlo
def sparse_oracle(Xs, y, e, rng, frac_zero=1.0 / 3.0):
    """GLM oracle with a third of the coefficients set to zero.

    A random third of the non-intercept coefficients is set to zero. The remaining coefficients are those of the best
    Poisson GLM on that support, fitted to the means of the unpenalised GLM on all coefficients (pseudo-responses).
    Zeroing coefficients of the fitted model directly would destroy the cancellations between the strongly
    correlated spline columns and give absurd rates. Returns ``(beta_star, support)`` with ``support[j]`` True for
    the non-zero coefficients (the intercept included).
    """
    offset = np.log(e)
    beta_full, _ = fit_poisson_glm(Xs, y, offset, ridge=1e-9, tol=1e-12, max_iter=100)
    mu_full = np.exp(Xs @ beta_full + offset)
    p = Xs.shape[1]
    n_zero = int(round(frac_zero * (p - 1)))
    zero = rng.choice(np.arange(1, p), size=n_zero, replace=False)
    support = np.ones(p, dtype=bool)
    support[zero] = False
    beta_s, _ = fit_poisson_glm(Xs[:, support], mu_full, offset, ridge=0.0, tol=1e-12, max_iter=100)
    beta = np.zeros(p)
    beta[support] = beta_s
    return beta, support


def support_metrics(selected, truth) -> dict[str, float]:
    """Exact recovery of the support, false-positive rate (zeros kept) and false-negative rate (signals dropped).
    The intercept (index 0) is ignored."""
    s, t = np.asarray(selected, dtype=bool)[1:], np.asarray(truth, dtype=bool)[1:]
    return {
        "exact": float(np.array_equal(s, t)),
        "fpr": float((s & ~t).sum() / max((~t).sum(), 1)),
        "fnr": float((~s & t).sum() / max(t.sum(), 1)),
        "size": float(s.sum()),
    }


LASSO_CRITERIA = ["CV", "CV-1se", "AIC", "BIC"]
RIDGE_CRITERIA = ["CV", "AIC", "BIC"]
METHODS = ([f"lasso {c}" for c in LASSO_CRITERIA] + [f"lasso {c} + refit" for c in LASSO_CRITERIA]
           + [f"ridge {c}" for c in RIDGE_CRITERIA] + ["GLM (all coefficients)", "GLM (true support)"])
_STATE: dict = {}


def _replicate(rng):
    """One Monte Carlo replication: returns ``{method: (error, size, exact, fpr, fnr, failed, edge)}``."""
    Xs, beta_star, e = _STATE["Xs"], _STATE["beta_star"], _STATE["e"]
    n, alpha, n_lambda, folds = _STATE["n"], _STATE["alpha"], _STATE["n_lambda"], _STATE["folds"]
    N, p = Xs.shape
    offset = np.log(e)
    mu_star = np.exp(Xs @ beta_star + offset)
    truth = beta_star != 0.0
    res = {}

    def record(name, beta, support=None, failed=False, edge=False):
        mu_hat = np.exp(np.clip(Xs @ beta + offset, -_ETA_MAX, _ETA_MAX))
        sel = (np.abs(beta) > 1e-10) if support is None else support
        m = support_metrics(sel, truth)
        res[name] = (excess_deviance(mu_star, mu_hat), m["size"], m["exact"], m["fpr"], m["fnr"], float(failed), float(edge))

    idx = rng.integers(0, N, size=n)
    X, off = Xs[idx], offset[idx]
    y = draw_responses(mu_star[idx], alpha, rng)
    for kind, l1, crits in (("lasso", 1.0, LASSO_CRITERIA), ("ridge", 0.0, RIDGE_CRITERIA)):
        lams = lambda_grid(X, y, off, 1.0, n_lambda, _STATE["ratio"])
        betas, _ = regularization_path(X, y, off, lams, l1)
        aic, bic, _ = information_criteria(X, y, off, betas, lams, l1)
        cv = cv_curve(X, y, off, lams, l1, folds, rng)
        for c in crits:
            i = select_index(c, lams, cv, aic, bic)
            edge = i == len(lams) - 1               # the chosen penalty is the smallest of the grid
            record(f"{kind} {c}", betas[i], edge=edge)
            if kind == "lasso":
                sup = np.abs(betas[i]) > 1e-10
                refit, ok = fit_poisson_glm(X[:, sup], y, off, ridge=1e-9)
                full = np.zeros(p); full[sup] = refit
                record(f"lasso {c} + refit", full, support=sup, failed=not ok, edge=edge)
    beta_all, ok = fit_poisson_glm(X, y, off, ridge=1e-9)
    record("GLM (all coefficients)", beta_all, support=np.ones(p, dtype=bool), failed=not ok)
    beta_t, ok = fit_poisson_glm(X[:, truth], y, off, ridge=1e-9)
    full = np.zeros(p); full[truth] = beta_t
    record("GLM (true support)", full, support=truth, failed=not ok)
    return res


def simulate_selection(Xs, beta_star, e, n, R, rng, alpha=0.0, n_lambda=30, folds=5, n_jobs=1, ratio=1e-4):
    """Monte Carlo of the penalty choice.

    Each replication draws ``n`` rows with replacement, simulates responses from the oracle, and fits the lasso and
    ridge paths. For the lasso, the penalty is chosen by cross-validation (minimum and one-standard-error rule), AIC
    and BIC; for the ridge, by cross-validation, AIC and BIC. Each lasso choice is evaluated as fitted (shrunk) and
    after refitting the unpenalised GLM on its support ("refit"). The unpenalised GLM on all coefficients and on the
    true support are references. The prediction error is the excess Poisson deviance of the fitted means over the
    oracle, in closed form on all rows.

    ``rng`` spawns one independent child generator per replication, so the result does not depend on ``n_jobs``
    (parallel replications use ``fork``; ``n_jobs=1`` runs serially).

    Returns ``{method: {'error', 'size', 'exact', 'fpr', 'fnr', 'failed', 'edge'}}`` with arrays of length ``R``;
    ``edge`` flags the replications whose chosen penalty is the smallest of the grid (a sign the grid is too short).
    """
    _STATE.update(Xs=Xs, beta_star=beta_star, e=e, n=n, alpha=alpha, n_lambda=n_lambda, folds=folds, ratio=ratio)
    children = rng.spawn(R)
    if n_jobs == 1:
        rows = [_replicate(c) for c in children]
    else:
        import multiprocessing as mp
        with mp.get_context("fork").Pool(n_jobs) as pool:
            rows = pool.map(_replicate, children, chunksize=1)
    keys = ("error", "size", "exact", "fpr", "fnr", "failed", "edge")
    return {m: {k: np.array([r[m][i] for r in rows]) for i, k in enumerate(keys)} for m in METHODS}

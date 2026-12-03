"""Empirical risk, losses and oracle simulation (project step 6).

Setting
-------
A model predicts the expected count ``mu_i = e_i * lambda(x_i)``. Its quality is a *risk*: the expected loss of a
fresh response. Three losses are compared: the Poisson deviance, the squared error and the log-loss of the event
"at least one departure".

Oracle simulation
-----------------
A rich model fitted on all the data is taken as the true function ``mu*``. Responses are simulated on the real
covariates. For a model with fitted mean ``mu_hat``, the **excess risk** under the Poisson deviance has a closed form,
whatever the noise law of ``Y`` (only ``E[Y] = mu*`` is used)::

    E[dev(Y, mu_hat)] - E[dev(Y, mu*)] = mean_i d(mu*_i, mu_hat_i),   d(a, b) = 2 [a log(a/b) - (a - b)]

It splits exactly into approximation error (the best model of the class, ``f_c``, against the oracle) and
estimation error (the fitted model against ``f_c``). For a Poisson GLM with log link, ``f_c`` matches the moments
``X' mu* = X' f_c`` and the Pythagorean identity ``d(mu*, mu_hat) = d(mu*, f_c) + d(f_c, mu_hat)`` holds.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import linalg
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.preprocessing import SplineTransformer

_TINY = 1e-12


# ----------------------------------------------------------------------------- losses
def unit_deviance(y, mu):
    """Poisson deviance of each unit, ``2 [y log(y/mu) - (y - mu)]`` (with ``0 log 0 = 0``)."""
    y = np.asarray(y, dtype=float)
    mu = np.maximum(np.asarray(mu, dtype=float), _TINY)
    ratio = np.where(y > 0, y / mu, 1.0)
    return 2.0 * (y * np.log(ratio) - (y - mu))


def event_logloss(y, mu):
    """Log-loss of the event ``Y >= 1`` with the Poisson probability ``p = 1 - exp(-mu)``."""
    p = np.clip(-np.expm1(-np.asarray(mu, dtype=float)), 1e-12, 1 - 1e-12)
    happened = np.asarray(y) > 0
    return -np.where(happened, np.log(p), np.log1p(-p))


def losses(y, mu) -> dict[str, float]:
    """Mean test losses of a set of predictions: deviance, squared error, event log-loss."""
    y = np.asarray(y, dtype=float)
    return {
        "deviance": float(unit_deviance(y, mu).mean()),
        "squared_error": float(((y - mu) ** 2).mean()),
        "event_logloss": float(event_logloss(y, mu).mean()),
    }


def excess_deviance(mu_star, mu_hat) -> float:
    """Mean over units of ``d(mu*, mu_hat)``: the excess Poisson-deviance risk of ``mu_hat`` over the oracle."""
    return float(unit_deviance(mu_star, mu_hat).mean())


# ----------------------------------------------------------------------------- Poisson GLM by IRLS
def fit_poisson_glm(X, y, offset, beta0=None, max_iter=60, tol=1e-10, ridge=1e-9):
    """Poisson regression with log link and offset, by iteratively reweighted least squares.

    ``y`` may be non-integer (pseudo-responses give the best-in-class model). Column 0 of ``X`` must be the
    intercept. The objective is the deviance plus ``ridge * ||beta||^2`` (intercept excluded); a tiny ``ridge``
    keeps the fit finite when a cell of the design contains only zero counts (quasi-separation: the MLE does not
    exist). A step-halving safeguard guarantees that the objective never increases. Returns ``(beta, converged)``.
    """
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    offset = np.asarray(offset, dtype=float)
    p = X.shape[1]
    if beta0 is None:
        beta = np.zeros(p)
        beta[0] = np.log(max(y.sum(), _TINY) / np.exp(offset).sum())
    else:
        beta = np.array(beta0, dtype=float)

    pen = np.full(p, ridge)
    pen[0] = 0.0

    def dev(b):
        return unit_deviance(y, np.exp(np.clip(offset + X @ b, -50, 50))).sum() + float(pen @ (b * b))

    d_old = dev(beta)
    converged = False
    for _ in range(max_iter):
        eta = offset + X @ beta
        mu = np.exp(np.clip(eta, -50, 50))
        z = eta - offset + (y - mu) / np.maximum(mu, _TINY)
        Xw = X * mu[:, None]
        new = np.linalg.solve(X.T @ Xw + np.diag(pen) + 1e-12 * np.eye(p), Xw.T @ z)
        step = 1.0
        while True:
            cand = beta + step * (new - beta)
            d_new = dev(cand)
            if d_new <= d_old + 1e-9 * abs(d_old) or step < 1e-4:
                break
            step /= 2
        beta = cand
        gap = abs(d_old - d_new)
        d_old = d_new
        if gap <= tol * max(abs(d_old), 1.0):
            converged = True
            break
    return beta, converged


def predict_mean(X, beta, offset):
    return np.exp(np.clip(np.asarray(offset) + np.asarray(X) @ beta, -50, 50))


# ----------------------------------------------------------------------------- designs
MODEL_ORDER = ["constant", "slot", "slot + centre", "full GLM", "rich GLM"]


def independent_columns(X, rel_tol: float = 1e-8) -> np.ndarray:
    """Indices (in the original order) of a maximal set of linearly independent columns of ``X``.

    Uses a column-pivoted QR. Columns that are exactly redundant on the data (for example ``weekend`` = Saturday +
    Sunday, or tensor-spline cells that no station occupies) are dropped, which leaves the column space unchanged.
    """
    R = linalg.qr(np.asarray(X, dtype=float), mode="r", pivoting=True)
    r_diag, piv = np.abs(np.diag(R[0])), R[1]
    rank = int((r_diag > rel_tol * r_diag[0]).sum())
    return np.sort(piv[:rank])


class Designer:
    """Builds the design matrix of each model class from the unit table.

    Spline bases are fixed on the covariates of the whole table (never on responses), so the same columns are used
    for every simulated training sample. The five classes are nested, so the approximation error can only decrease
    along ``MODEL_ORDER``.
    """

    def __init__(self, units: pd.DataFrame, n_knots: int = 5):
        self.units = units
        self.splines = {}
        for col in ["dist_centre_km", "n_stations_500m", "lat", "lng"]:
            st = SplineTransformer(n_knots=n_knots, degree=3, knots="quantile", include_bias=False)
            st.fit(units[[col]].to_numpy())
            self.splines[col] = st

    def _spline(self, col):
        return self.splines[col].transform(self.units[[col]].to_numpy())

    def matrices(self) -> dict[str, np.ndarray]:
        u = self.units
        n = len(u)
        one = np.ones((n, 1))
        slot = pd.get_dummies(u["slot"], drop_first=True).to_numpy(dtype=float)
        dow = pd.get_dummies(u["day_of_week"], drop_first=True).to_numpy(dtype=float)
        wk = u["weekend"].to_numpy(dtype=float)[:, None]
        hol = u["holiday"].to_numpy(dtype=float)[:, None]
        dom = ((u["day_of_month"].to_numpy(dtype=float) - 15.5) / 15.5)[:, None]
        centre = self._spline("dist_centre_km")
        full = np.hstack([
            one, slot, dow, wk, hol, dom,
            centre, self._spline("n_stations_500m"), self._spline("lat"), self._spline("lng"),
            slot * wk,
        ])
        # richer class: tensor product of the latitude and longitude splines (a smooth map) and slot x distance
        lat_b, lng_b = self._spline("lat"), self._spline("lng")
        tensor = (lat_b[:, :, None] * lng_b[:, None, :]).reshape(n, -1)
        slot_centre = (slot[:, :, None] * centre[:, None, :]).reshape(n, -1)
        designs = {
            "constant": one,
            "slot": np.hstack([one, slot]),
            "slot + centre": np.hstack([one, slot, centre]),
            "full GLM": full,
            "rich GLM": np.hstack([full, tensor, slot_centre]),
        }
        kept = {k: independent_columns(X) for k, X in designs.items()}
        slot_names = list(pd.get_dummies(u["slot"], drop_first=True).columns)
        dow_names = list(pd.get_dummies(u["day_of_week"], drop_first=True).columns)
        labels = (["intercept"] + [f"slot {s}" for s in slot_names] + [f"day {d}" for d in dow_names]
                  + ["weekend", "holiday", "day of month"]
                  + [f"{name} spline {j + 1}" for name, mat in [("distance to centre", centre),
                                                               ("stations within 500 m", self._spline("n_stations_500m")),
                                                               ("latitude", lat_b), ("longitude", lng_b)]
                     for j in range(mat.shape[1])]
                  + [f"slot {s} x weekend" for s in slot_names])
        self.full_labels = [labels[i] for i in kept["full GLM"]]      # names of the columns of the 'full GLM' design
        return {k: X[:, kept[k]] for k, X in designs.items()}


def gbm_features(units: pd.DataFrame):
    """Feature matrix and categorical mask of the gradient-boosting learner."""
    X = np.column_stack([
        units["slot"].cat.codes.to_numpy(),
        units["day_of_week"].cat.codes.to_numpy(),
        units["weekend"].to_numpy(dtype=float),
        units["holiday"].to_numpy(dtype=float),
        units["dist_centre_km"].to_numpy(),
        units["n_stations_500m"].to_numpy(),
        units["lat"].to_numpy(),
        units["lng"].to_numpy(),
        units["day_of_month"].to_numpy(dtype=float),
    ])
    mask = [True, True, False, False, False, False, False, False, False]
    return X, mask


def fit_gbm(X, mask, y, e, random_state=0, **kw):
    """Gradient boosting with the Poisson loss. Target ``y / e`` with weight ``e`` equals the offset model."""
    params = dict(loss="poisson", learning_rate=0.1, max_iter=400, max_leaf_nodes=31, min_samples_leaf=40,
                  l2_regularization=1.0, early_stopping=True, validation_fraction=0.15, n_iter_no_change=20,
                  categorical_features=mask, random_state=random_state)
    params.update(kw)
    model = HistGradientBoostingRegressor(**params)
    model.fit(X, y / e, sample_weight=e)
    return model


# ----------------------------------------------------------------------------- oracle decomposition
def best_in_class(X, mu_star, offset, beta0=None):
    """Best model of the class under the deviance: Poisson GLM fitted on the pseudo-responses ``mu*``."""
    beta, ok = fit_poisson_glm(X, mu_star, offset, beta0=beta0, tol=1e-14, max_iter=200)
    return beta, predict_mean(X, beta, offset), ok


def theoretical_estimation_error(X, mu_star, f_c, alpha: float, n: int) -> float:
    """First-order estimation error ``tr(A^-1 B) / n`` for training sets of ``n`` rows drawn with replacement.

    ``A = mean f_c x x'`` and ``B = mean [Var(Y) + (mu* - f_c)^2] x x'``, with ``Var(Y) = mu* (1 + alpha mu*)``.
    For a correct class and Poisson noise this reduces to ``p / n``.
    """
    var = mu_star * (1.0 + alpha * mu_star) + (mu_star - f_c) ** 2
    A = (X * f_c[:, None]).T @ X / len(X)
    B = (X * var[:, None]).T @ X / len(X)
    return float(np.trace(np.linalg.solve(A, B)) / n)


def draw_responses(mu, alpha: float, rng):
    """Poisson (``alpha = 0``) or negative binomial responses with mean ``mu`` and variance ``mu + alpha mu^2``."""
    if alpha > 0:
        mu = mu * rng.gamma(1.0 / alpha, alpha, size=np.shape(mu))
    return rng.poisson(mu)


def simulate_excess_risk(designs, mu_star, e, n, R, rng, alpha=0.0, ridge=1e-9):
    """Monte Carlo decomposition of the excess deviance risk of each model class.

    ``designs`` maps a name to its design matrix on the N real rows. Each replication draws ``n`` rows with
    replacement, simulates their responses from the oracle and fits every class. The excess risk is measured on all
    N rows, in closed form, so that no test-set noise enters.

    ``ridge`` is the tiny penalty of the fits on the simulated samples (see ``fit_poisson_glm``); the best-in-class
    model ``f_c`` is always the unpenalised population fit.

    Returns, for each model, arrays of length R: ``total`` (excess risk), ``estimation`` (total minus the
    approximation error), ``pythag`` (direct ``d(f_c, mu_hat)``), and the number of non-converged fits.
    """
    N = len(mu_star)
    offset = np.log(e)
    fits = {name: best_in_class(X, mu_star, offset) for name, X in designs.items()}
    out = {name: {"approx": excess_deviance(mu_star, fc), "total": np.empty(R), "pythag": np.empty(R),
                  "failed": 0, "f_c": fc} for name, (_, fc, _) in fits.items()}
    for r in range(R):
        idx = rng.integers(0, N, size=n)
        y = draw_responses(mu_star[idx], alpha, rng)
        for name, X in designs.items():
            beta_c = fits[name][0]
            beta, ok = fit_poisson_glm(X[idx], y, offset[idx], beta0=beta_c, ridge=ridge)
            out[name]["failed"] += int(not ok)
            mu_hat = predict_mean(X, beta, offset)
            out[name]["total"][r] = excess_deviance(mu_star, mu_hat)
            out[name]["pythag"][r] = excess_deviance(out[name]["f_c"], mu_hat)
    for name in out:
        out[name]["estimation"] = out[name]["total"] - out[name]["approx"]
    return out

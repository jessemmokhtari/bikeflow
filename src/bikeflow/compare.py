"""Classical models against machine learning, with the Poisson deviance as the common loss (project step 10).

Every model is "loss + regularization": the same loss (the Poisson deviance of the predicted mean ``mu_i = e_i rate_i``)
and a different way of keeping the fit from being too flexible.

=================  ==========================  =====================================================
model              loss                        regularization
=================  ==========================  =====================================================
GLM                Poisson deviance            none (41 parameters)
ridge GLM          Poisson deviance + L2       penalty ``alpha`` on 99 standardised coefficients
tree               Poisson deviance            number of leaves, minimum leaf size
boosting           Poisson deviance            shrinkage, leaves per tree, L2 on leaves, early stopping
k nearest          local Poisson likelihood    number of neighbours ``k`` (average over a neighbourhood)
=================  ==========================  =====================================================

The module also holds the evaluation tools: calibration by decile, the Lorenz curve and Gini index of a ranking, a paired
cluster bootstrap of a deviance difference, the Nadeau-Bengio correction for repeated splits, and a repeated
cross-validation that holds out whole days.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import PoissonRegressor
from sklearn.neighbors import NearestNeighbors
from sklearn.tree import DecisionTreeRegressor

from . import regularization as reg
from . import risk

MODELS = ["GLM", "ridge GLM", "tree", "boosting", "k nearest"]
_MIN_RATE = 1e-4          # predictions are floored so that the deviance of a unit with y > 0 stays finite


# ----------------------------------------------------------------------------- data
@dataclass
class Data:
    """Arrays shared by all models (one row per station x day x slot unit)."""
    y: np.ndarray
    e: np.ndarray
    day: np.ndarray
    station: np.ndarray
    slot: np.ndarray            # integer code of the time slot (the exposure depends on it only)
    X_glm: np.ndarray           # standardised full-GLM design (intercept first)
    X_rich: np.ndarray          # standardised rich-GLM design (intercept first)
    X_tree: np.ndarray          # raw features of trees and boosting
    tree_mask: list             # which features of X_tree are categorical
    X_knn: np.ndarray           # features of the nearest-neighbour model

    @property
    def n(self) -> int:
        return len(self.y)


def build_data(units: pd.DataFrame) -> Data:
    """Design matrices of every model from the unit table of ``bikeflow.data.build_units``."""
    des = risk.Designer(units).matrices()
    X_glm, _ = reg.standardize_columns(des["full GLM"])
    X_rich, _ = reg.standardize_columns(des["rich GLM"])
    X_tree, mask = risk.gbm_features(units)
    X_knn = np.column_stack([units["dist_centre_km"], units["n_stations_500m"], units["lat"], units["lng"],
                             units["weekend"].astype(float), units["holiday"].astype(float), units["day_of_month"]]).astype(float)
    return Data(y=units["y"].to_numpy(float), e=units["exposure_h"].to_numpy(float), day=units["day_of_month"].to_numpy(),
                station=units["start_station_id"].to_numpy(), slot=units["slot"].cat.codes.to_numpy(),
                X_glm=X_glm, X_rich=X_rich, X_tree=X_tree, tree_mask=mask, X_knn=X_knn)


# ----------------------------------------------------------------------------- nearest neighbours
class KnnPoisson:
    """Nearest-neighbour rate estimate: within a time slot, the rate of a unit is the total count over the total
    exposure of its ``k`` nearest training units (standardised features), plus ``pseudo_hours`` of exposure at the
    slot's average rate so that the prediction never is zero. This is the local maximum-likelihood estimate of a Poisson
    rate on a neighbourhood. All units of a slot have the same exposure, so the neighbours need no weights."""

    def __init__(self, k: int = 50, pseudo_hours: float = 1.0):
        self.k, self.pseudo_hours = k, pseudo_hours

    def fit(self, X, y, e, slot):
        X = np.asarray(X, dtype=float)
        self.mean_, self.sd_ = X.mean(axis=0), np.where(X.std(axis=0) > 0, X.std(axis=0), 1.0)
        Z = (X - self.mean_) / self.sd_
        self.nn_, self.y_, self.e_, self.rate0_ = {}, {}, {}, {}
        for s in np.unique(slot):
            m = slot == s
            self.nn_[s] = NearestNeighbors(n_neighbors=self.k).fit(Z[m])
            self.y_[s], self.e_[s] = y[m], float(e[m][0])
            self.rate0_[s] = y[m].sum() / e[m].sum()
        return self

    def predict_rate(self, X, slot, exclude_self: bool = False):
        """Predicted rate per hour. ``exclude_self=True`` predicts training rows without using themselves."""
        Z = (np.asarray(X, dtype=float) - self.mean_) / self.sd_
        rate = np.empty(len(Z))
        for s, nn in self.nn_.items():
            m = np.where(slot == s)[0]
            if len(m) == 0:
                continue
            kk = self.k + (1 if exclude_self else 0)
            ind = nn.kneighbors(Z[m], n_neighbors=kk, return_distance=False)
            if exclude_self:
                ind = ind[:, 1:]
            total_y = self.y_[s][ind].sum(axis=1)
            rate[m] = (total_y + self.pseudo_hours * self.rate0_[s]) / (self.k * self.e_[s] + self.pseudo_hours)
        return rate


# ----------------------------------------------------------------------------- fitting
def fit_predict(model: str, hp: dict, d: Data, tr, te, also_train: bool = False):
    """Fit ``model`` on rows ``tr`` and predict the mean count ``mu`` on rows ``te`` (and on ``tr`` if asked).

    Returns ``(mu_te, mu_tr_or_None, info)``; ``info`` holds a complexity measure (number of parameters or leaves).
    """
    y, e = d.y, d.e
    off = np.log(e)
    if model == "GLM":
        beta, _ = risk.fit_poisson_glm(d.X_glm[tr], y[tr], off[tr], ridge=1e-9)
        rate = lambda idx: np.exp(d.X_glm[idx] @ beta)
        info = {"parameters": d.X_glm.shape[1]}
    elif model == "ridge GLM":
        m = PoissonRegressor(alpha=hp["alpha"], tol=1e-9, max_iter=500).fit(d.X_rich[tr][:, 1:], y[tr] / e[tr], sample_weight=e[tr])
        rate = lambda idx: m.predict(d.X_rich[idx][:, 1:])
        info = {"parameters": d.X_rich.shape[1]}
    elif model == "tree":
        m = DecisionTreeRegressor(criterion="poisson", max_leaf_nodes=hp["max_leaf_nodes"], min_samples_leaf=hp["min_samples_leaf"],
                                  random_state=0).fit(d.X_tree[tr], y[tr] / e[tr], sample_weight=e[tr])
        rate = lambda idx: m.predict(d.X_tree[idx])
        info = {"leaves": int(m.get_n_leaves())}
    elif model == "boosting":
        m = risk.fit_gbm(d.X_tree[tr], d.tree_mask, y[tr], e[tr], random_state=0, **hp)
        rate = lambda idx: m.predict(d.X_tree[idx])
        info = {"trees": int(m.n_iter_), "leaves per tree": hp.get("max_leaf_nodes", 31)}
    elif model == "k nearest":
        m = KnnPoisson(hp["k"]).fit(d.X_knn[tr], y[tr], e[tr], d.slot[tr])
        rate = lambda idx: m.predict_rate(d.X_knn[idx], d.slot[idx])
        info = {"k": hp["k"]}
    else:
        raise ValueError(model)
    mu_te = np.maximum(rate(te), _MIN_RATE) * e[te]
    mu_tr = None
    if also_train:
        if model == "k nearest":
            r_tr = m.predict_rate(d.X_knn[tr], d.slot[tr], exclude_self=True)
        else:
            r_tr = rate(tr)
        mu_tr = np.maximum(r_tr, _MIN_RATE) * e[tr]
    return mu_te, mu_tr, info


def deviance(y, mu) -> float:
    """Mean Poisson deviance per unit."""
    return float(risk.unit_deviance(y, mu).mean())


# ----------------------------------------------------------------------------- evaluation tools
def calibration_table(y, mu, e, q: int = 10) -> pd.DataFrame:
    """Predicted against observed mean count by decile of the predicted rate (units grouped by ``mu / e``)."""
    bins = pd.qcut(mu / e, q, labels=False, duplicates="drop")
    t = pd.DataFrame({"predicted": pd.Series(mu).groupby(bins).mean(), "observed": pd.Series(y).groupby(bins).mean(),
                      "units": pd.Series(mu).groupby(bins).size()})
    t["ratio"] = t["predicted"] / t["observed"]
    return t


def lorenz_curve(y, mu, e):
    """Lorenz curve of a ranking: units sorted by increasing predicted rate ``mu / e``; returns the cumulative share of
    exposure and the cumulative share of observed events (both starting at 0)."""
    order = np.argsort(mu / e, kind="stable")
    x = np.concatenate([[0.0], np.cumsum(e[order]) / e.sum()])
    L = np.concatenate([[0.0], np.cumsum(y[order]) / y.sum()])
    return x, L


def gini_index(y, mu, e) -> float:
    """Gini index of the ranking, ``1 - 2 * area under the Lorenz curve`` (0: no discrimination)."""
    x, L = lorenz_curve(y, mu, e)
    return float(1.0 - 2.0 * np.trapezoid(L, x))


def paired_cluster_bootstrap(d, clusters, B: int, rng, level: float = 0.95):
    """Paired bootstrap of the mean of per-unit differences ``d``, resampling whole clusters (e.g. stations).

    Returns ``(mean, lower, upper, se)``; with every unit its own cluster this is the ordinary bootstrap.
    """
    d = np.asarray(d, dtype=float)
    _, inv = np.unique(clusters, return_inverse=True)
    G = inv.max() + 1
    s = np.bincount(inv, weights=d, minlength=G)
    m = np.bincount(inv, minlength=G).astype(float)
    idx = rng.integers(0, G, size=(B, G))
    means = s[idx].sum(axis=1) / m[idx].sum(axis=1)
    lo, hi = np.quantile(means, [(1 - level) / 2, (1 + level) / 2])
    return float(d.mean()), float(lo), float(hi), float(means.std(ddof=1))


def nadeau_bengio(diffs, test_over_train: float):
    """Corrected resampled t-test of the mean difference over repeated splits.

    The variance of the mean is ``(1/R + n_test/n_train) s^2`` instead of ``s^2 / R``: splits share data, so their
    differences are positively correlated. Returns ``(mean, se_naive, se_corrected, p-value)`` (two-sided, ``R-1`` df).
    """
    diffs = np.asarray(diffs, dtype=float)
    R = len(diffs)
    s2 = diffs.var(ddof=1)
    se_naive = np.sqrt(s2 / R)
    se_corr = np.sqrt((1.0 / R + test_over_train) * s2)
    t = diffs.mean() / se_corr
    return float(diffs.mean()), float(se_naive), float(se_corr), float(2 * stats.t.sf(abs(t), R - 1))


# ----------------------------------------------------------------------------- repeated cross-validation by day
_STATE: dict = {}


def _one_split(task):
    rng, models = task
    d, hps, n_train_days = _STATE["d"], _STATE["hps"], _STATE["n_train_days"]
    days = np.unique(d.day)
    train_days = rng.choice(days, size=n_train_days, replace=False)
    in_train = np.isin(d.day, train_days)
    tr, te = np.where(in_train)[0], np.where(~in_train)[0]
    out = {}
    for m in models:
        mu_te, _, _ = fit_predict(m, hps[m], d, tr, te)
        out[m] = (deviance(d.y[te], mu_te), float(mu_te.sum() / d.y[te].sum()), gini_index(d.y[te], mu_te, d.e[te]))
    return out


def repeated_day_cv(d: Data, hps: dict, R: int, rng, models=None, n_train_days: int = 21, n_jobs: int = 1):
    """Repeated cross-validation that holds out whole days: each split trains on ``n_train_days`` random days and tests on
    the others (no station-day is cut between train and test). Hyper-parameters ``hps`` are fixed across splits.

    Returns ``{model: {'deviance': (R,), 'calibration': (R,), 'gini': (R,)}}``; one child generator per split, so the
    result does not depend on ``n_jobs``.
    """
    models = list(MODELS if models is None else models)
    _STATE.update(d=d, hps=hps, n_train_days=n_train_days)
    tasks = [(c, models) for c in rng.spawn(R)]
    if n_jobs == 1:
        rows = [_one_split(t) for t in tasks]
    else:
        import multiprocessing as mp
        with mp.get_context("fork").Pool(n_jobs) as pool:
            rows = pool.map(_one_split, tasks, chunksize=1)
    return {m: {k: np.array([r[m][i] for r in rows]) for i, k in enumerate(("deviance", "calibration", "gini"))} for m in models}

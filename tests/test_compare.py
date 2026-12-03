import numpy as np
import pytest

from bikeflow import compare as C


@pytest.fixture(scope="module")
def data():
    """Synthetic units: 60 stations x 12 days x 3 slots, rate depending on slot, a station position and weekends."""
    rng = np.random.default_rng(3)
    S, D, K = 60, 12, 3
    st = np.repeat(np.arange(S), D * K)
    day = np.tile(np.repeat(np.arange(1, D + 1), K), S)
    slot = np.tile(np.arange(K), S * D)
    pos = rng.uniform(0, 1, S)[st]
    weekend = (day % 7 >= 5).astype(float)
    e = np.array([6.0, 4.0, 6.0])[slot]
    rate = np.exp(0.2 + 0.6 * slot - 1.5 * (pos - 0.5) ** 2 * 4 + 0.3 * weekend)
    y = rng.poisson(e * rate).astype(float)
    n = len(y)
    X_glm = np.column_stack([np.ones(n), (slot == 1) * 1.0, (slot == 2) * 1.0, pos, weekend])
    X_rich = np.column_stack([X_glm, pos ** 2, pos * weekend])
    X_tree = np.column_stack([slot, pos, weekend, day])
    X_knn = np.column_stack([pos, weekend, day])
    return C.Data(y=y, e=e, day=day, station=st, slot=slot, X_glm=X_glm, X_rich=X_rich, X_tree=X_tree,
                  tree_mask=[True, False, False, False], X_knn=X_knn)


HPS = {"GLM": {}, "ridge GLM": {"alpha": 1e-4}, "tree": {"max_leaf_nodes": 12, "min_samples_leaf": 20},
       "boosting": {"max_leaf_nodes": 8, "max_iter": 80, "min_samples_leaf": 20, "learning_rate": 0.1}, "k nearest": {"k": 15}}


def test_gini_of_a_perfect_ranking_and_of_a_random_one():
    rng = np.random.default_rng(0)
    e = np.ones(5000)
    mu = rng.uniform(0.5, 5, 5000)
    y = rng.poisson(mu).astype(float)
    assert C.gini_index(y, mu, e) > 0.2                                     # informative ranking
    assert abs(C.gini_index(y, rng.permutation(mu), e)) < 0.03              # random ranking
    assert C.gini_index(y, mu, e) < C.gini_index(y, y + 1e-6 * rng.uniform(size=5000), e) + 1e-12   # the order of y itself is best


def test_lorenz_curve_endpoints_and_monotonicity():
    rng = np.random.default_rng(1)
    e = rng.choice([1.0, 2.0], 300)
    mu = rng.uniform(1, 3, 300) * e
    y = rng.poisson(mu).astype(float)
    x, L = C.lorenz_curve(y, mu, e)
    assert x[0] == L[0] == 0.0 and x[-1] == pytest.approx(1.0) and L[-1] == pytest.approx(1.0)
    assert np.all(np.diff(x) > 0) and np.all(np.diff(L) >= 0)
    assert np.interp(0.5, x, L) < 0.5                                     # an informative ranking lies below the diagonal


def test_calibration_table_of_the_true_means_is_close_to_one():
    rng = np.random.default_rng(2)
    e = np.ones(200_000)
    mu = rng.uniform(0.5, 8, 200_000)
    t = C.calibration_table(rng.poisson(mu).astype(float), mu, e)
    assert len(t) == 10 and np.all(np.abs(t["ratio"] - 1) < 0.03) and t["units"].sum() == 200_000


def test_knn_matches_a_brute_force_neighbourhood_and_excludes_itself():
    rng = np.random.default_rng(4)
    n, k = 400, 7
    X = rng.normal(size=(n, 2)); slot = rng.integers(0, 2, n); e = np.where(slot == 0, 4.0, 6.0)
    y = rng.poisson(e * 1.5).astype(float)
    m = C.KnnPoisson(k).fit(X, y, e, slot)
    probe = rng.normal(size=(5, 2)); ps = np.array([0, 1, 0, 1, 0])
    got = m.predict_rate(probe, ps)
    for i in range(5):
        sel = np.where(slot == ps[i])[0]
        Z = (X[sel] - m.mean_) / m.sd_; z = (probe[i] - m.mean_) / m.sd_
        nb = sel[np.argsort(((Z - z) ** 2).sum(1))[:k]]
        want = (y[nb].sum() + m.rate0_[ps[i]]) / (k * e[nb][0] + 1.0)
        assert got[i] == pytest.approx(want)
    loo = m.predict_rate(X, slot, exclude_self=True)
    full = m.predict_rate(X, slot)
    assert not np.allclose(loo, full) and np.all(loo > 0)


@pytest.mark.parametrize("model", C.MODELS)
def test_every_model_beats_the_constant_and_returns_positive_means(data, model):
    tr = np.where(data.day <= 8)[0]; te = np.where(data.day > 8)[0]
    mu, mu_tr, info = C.fit_predict(model, HPS[model], data, tr, te, also_train=True)
    assert mu.shape == (len(te),) and np.all(mu > 0) and mu_tr.shape == (len(tr),) and info
    const = np.full(len(te), data.y[tr].sum() / data.e[tr].sum()) * data.e[te]
    assert C.deviance(data.y[te], mu) < C.deviance(data.y[te], const)


def test_paired_cluster_bootstrap_covers_the_true_difference_and_widens_with_clusters():
    rng = np.random.default_rng(5)
    G, m = 80, 25
    clusters = np.repeat(np.arange(G), m)
    d = 0.3 + np.repeat(rng.normal(0, 1.0, G), m) + rng.normal(0, 1.0, G * m)         # cluster effect + noise
    mean, lo, hi, se = C.paired_cluster_bootstrap(d, clusters, 1500, np.random.default_rng(1))
    _, lo_u, hi_u, se_u = C.paired_cluster_bootstrap(d, np.arange(len(d)), 1500, np.random.default_rng(1))
    assert lo < mean < hi and lo < 0.3 + 0.5 and se > 2 * se_u                         # ignoring the clusters understates the error
    assert mean == pytest.approx(d.mean())


def test_nadeau_bengio_is_more_conservative_than_the_naive_error():
    rng = np.random.default_rng(6)
    diffs = rng.normal(0.1, 0.2, 50)
    mean, se_n, se_c, p = C.nadeau_bengio(diffs, 9 / 21)
    assert se_c > se_n and 0 <= p <= 1 and mean == pytest.approx(diffs.mean())
    assert se_c == pytest.approx(np.sqrt((1 / 50 + 9 / 21) * diffs.var(ddof=1)))


def test_repeated_day_cv_shapes_and_independence_of_jobs(data):
    run = lambda jobs: C.repeated_day_cv(data, HPS, 3, np.random.default_rng(8), models=["GLM", "tree", "k nearest"], n_train_days=8, n_jobs=jobs)
    a, b = run(1), run(2)
    assert set(a) == {"GLM", "tree", "k nearest"} and a["GLM"]["deviance"].shape == (3,)
    for m in a:
        assert np.allclose(a[m]["deviance"], b[m]["deviance"])

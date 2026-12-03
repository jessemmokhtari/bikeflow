import numpy as np
import pytest
import statsmodels.api as sm

from bikeflow import glm as M
from bikeflow.risk import draw_responses, fit_poisson_glm


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(21)
    n, p = 1500, 5
    X = np.column_stack([np.ones(n), rng.normal(size=(n, p - 1))])
    e = rng.choice([1.0, 2.0, 4.0], size=n)
    beta = np.array([0.3, 0.4, -0.3, 0.0, 0.2])
    y = draw_responses(e * np.exp(X @ beta), 0.5, rng).astype(float)
    groups = rng.integers(0, 40, size=n)
    return X, y, np.log(e), beta, groups


@pytest.fixture(scope="module")
def fit(data):
    X, y, off, _, _ = data
    beta, ok = fit_poisson_glm(X, y, off, ridge=0.0, tol=1e-13)
    assert ok
    return beta, np.exp(X @ beta + off)


def test_naive_covariance_matches_statsmodels(data, fit):
    X, y, off, _, _ = data
    res = sm.GLM(y, X, family=sm.families.Poisson(), offset=off).fit()
    assert np.allclose(np.sqrt(np.diag(M.naive_cov(X, fit[1]))), res.bse, rtol=1e-5)


def test_quasi_poisson_matches_statsmodels_scale(data, fit):
    X, y, off, _, _ = data
    res = sm.GLM(y, X, family=sm.families.Poisson(), offset=off).fit(scale="X2")
    phi = M.pearson_dispersion(y, fit[1], X.shape[1])
    assert phi == pytest.approx(res.scale, rel=1e-6)
    assert np.allclose(np.sqrt(np.diag(M.naive_cov(X, fit[1]) * phi)), res.bse, rtol=1e-5)


def test_robust_and_cluster_covariances_match_statsmodels(data, fit):
    X, y, off, _, groups = data
    model = sm.GLM(y, X, family=sm.families.Poisson(), offset=off)
    hc0 = model.fit(cov_type="HC0")
    assert np.allclose(np.sqrt(np.diag(M.robust_cov(X, y, fit[1], hc1=False))), hc0.bse, rtol=1e-4)
    n, p = X.shape
    assert np.allclose(M.robust_cov(X, y, fit[1]), M.robust_cov(X, y, fit[1], hc1=False) * n / (n - p))
    cl = model.fit(cov_type="cluster", cov_kwds={"groups": groups})
    assert np.allclose(np.sqrt(np.diag(M.cluster_cov(X, y, fit[1], groups))), cl.bse, rtol=1e-4)


def test_overdispersion_makes_the_naive_covariance_too_small(data, fit):
    X, y, off, _, _ = data
    phi = M.pearson_dispersion(y, fit[1], X.shape[1])
    assert phi > 2.0
    ratio = np.sqrt(np.diag(M.robust_cov(X, y, fit[1]))) / np.sqrt(np.diag(M.naive_cov(X, fit[1])))
    assert np.all(ratio > 1.5)


def test_wald_interval_and_block_test(data, fit):
    X, y, off, _, _ = data
    beta, mu = fit
    cov = M.naive_cov(X, mu)
    lo, hi = M.wald_interval(beta, cov)
    assert np.allclose((lo + hi) / 2, beta) and np.all(hi > lo)
    stat, df, pval = M.wald_block_test(beta, cov, np.array([1, 2]))
    res = sm.GLM(y, X, family=sm.families.Poisson(), offset=off).fit()
    ref = res.wald_test(np.eye(5)[[1, 2]], scalar=True, use_f=False)
    assert df == 2 and stat == pytest.approx(float(ref.statistic), rel=1e-4) and pval == pytest.approx(float(ref.pvalue), rel=1e-3)


def test_parametric_bootstrap_interval_contains_the_estimate_and_is_reproducible(data, fit):
    X, y, off, _, _ = data
    beta, mu = fit
    run = lambda: M.parametric_bootstrap_ci(X, off, beta, 0.5, 60, np.random.default_rng(4))
    (lo, hi), (lo2, hi2) = run(), run()
    assert np.all(lo < beta) and np.all(beta < hi) and np.array_equal(lo, lo2)


def test_coverage_is_nominal_for_poisson_and_naive_fails_under_overdispersion():
    rng = np.random.default_rng(5)
    N, p = 4000, 4
    X = np.column_stack([np.ones(N), rng.normal(size=(N, p - 1))])
    e = rng.choice([1.0, 2.0, 4.0], size=N)
    beta_star = np.array([1.0, 0.3, -0.2, 0.0])
    pois = M.simulate_coverage(X, beta_star, e, 400, 300, np.random.default_rng(1), alpha=0.0)
    over = M.simulate_coverage(X, beta_star, e, 400, 300, np.random.default_rng(1), alpha=0.8)
    cov = lambda r, m: r[m]["cover"].mean()
    assert 0.92 < cov(pois, "naive Poisson") < 0.98
    assert cov(over, "naive Poisson") < 0.85                      # far below 95%
    assert cov(over, "robust (HC1)") > 0.92 and cov(over, "quasi-Poisson") > cov(over, "naive Poisson") + 0.05
    assert pois["failed"].sum() == 0 and over["failed"].sum() == 0


def test_coverage_simulation_is_independent_of_the_number_of_jobs():
    rng = np.random.default_rng(6)
    N = 800
    X = np.column_stack([np.ones(N), rng.normal(size=(N, 2))])
    e = np.ones(N)
    beta_star = np.array([1.0, 0.2, -0.1])
    run = lambda jobs: M.simulate_coverage(X, beta_star, e, 120, 6, np.random.default_rng(3), alpha=0.3, R_boot=2, B=20, n_jobs=jobs)
    a, b = run(1), run(2)
    assert np.allclose(a["beta"], b["beta"]) and np.array_equal(a["robust (HC1)"]["cover"], b["robust (HC1)"]["cover"])
    assert a["parametric bootstrap"]["cover"].shape == (2, 3)


def test_nb_glm_matches_statsmodels_for_a_fixed_alpha(data):
    X, y, off, _, _ = data
    alpha = 0.5
    beta, ok, cov = M.fit_nb_glm(X, y, off, alpha)
    ref = sm.GLM(y, X, family=sm.families.NegativeBinomial(alpha=alpha), offset=off).fit(tol=1e-12)
    assert ok and np.allclose(beta, ref.params, atol=1e-6) and np.allclose(np.sqrt(np.diag(cov)), ref.bse, rtol=1e-4)


def test_nb_mle_matches_statsmodels_and_loglik_helpers(data):
    X, y, off, _, _ = data
    beta, alpha, ll, cov = M.fit_nb_mle(X, y, off)
    ref = sm.NegativeBinomial(y, X, offset=off).fit(disp=0, maxiter=200)
    assert alpha == pytest.approx(float(ref.params[-1]), rel=0.02)
    assert ll == pytest.approx(float(ref.llf), rel=1e-5)
    mu = np.exp(X @ beta + off)
    assert M.nb_loglik(y, mu, 1e-6) == pytest.approx(M.poisson_loglik(y, mu), rel=1e-4)      # alpha -> 0 is the Poisson law
    assert ll > M.poisson_loglik(y, np.exp(X @ fit_poisson_glm(X, y, off, ridge=0.0)[0] + off))   # overdispersed data: NB beats Poisson

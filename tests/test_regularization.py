import numpy as np
import pytest
from scipy import optimize
from sklearn.linear_model import PoissonRegressor

from bikeflow import regularization as G
from bikeflow.risk import draw_responses, fit_poisson_glm


@pytest.fixture(scope="module")
def problem():
    """Small Poisson problem: 600 rows, 7 standardised columns (3 active), exposure 1 to 4."""
    rng = np.random.default_rng(11)
    n, p = 600, 7
    Z = rng.normal(size=(n, p - 1))
    Z[:, 1] = 0.7 * Z[:, 0] + 0.3 * Z[:, 1]                    # a correlated pair
    X, _ = G.standardize_columns(np.column_stack([np.ones(n), Z]))
    e = rng.choice([1.0, 2.0, 4.0], size=n)
    beta = np.array([0.4, 0.5, 0.0, -0.4, 0.0, 0.3, 0.0])
    y = rng.poisson(e * np.exp(X @ beta)).astype(float)
    return X, y, np.log(e), beta


def test_standardize_columns_keeps_intercept_and_unit_scale(problem):
    X = problem[0]
    assert np.allclose(X[:, 0], 1.0) and np.allclose(X[:, 1:].std(axis=0), 1.0)


def test_lasso_satisfies_kkt_conditions(problem):
    X, y, off, _ = problem
    for lam in (0.2, 0.05, 0.01):
        beta, ok = G.fit_elastic_net(X, y, off, lam, 1.0)
        assert ok and G.kkt_violation(X, y, off, beta, lam) < 1e-5


def test_lasso_is_exactly_zero_above_lambda_max(problem):
    X, y, off, _ = problem
    lmax = G.lambda_max(X, y, off)
    beta, _ = G.fit_elastic_net(X, y, off, 1.01 * lmax, 1.0)
    assert np.all(beta[1:] == 0.0)
    beta2, _ = G.fit_elastic_net(X, y, off, 0.9 * lmax, 1.0)
    assert np.count_nonzero(beta2[1:]) >= 1


def test_lasso_matches_an_independent_proximal_gradient(problem):
    X, y, off, _ = problem
    lam = 0.03
    beta, _ = G.fit_elastic_net(X, y, off, lam, 1.0)
    n = len(y)
    b = beta.copy() * 0.0
    b[0] = np.log(y.sum() / np.exp(off).sum())
    L = 5.0 * np.max(np.exp(X @ beta + off)) * np.linalg.norm(X, 2) ** 2 / n      # crude Lipschitz bound near the optimum
    step = 1.0 / L
    for _ in range(60000):
        g = X.T @ (np.exp(np.clip(X @ b + off, -30, 30)) - y) / n
        b = b - step * g
        b[1:] = np.sign(b[1:]) * np.maximum(np.abs(b[1:]) - step * lam, 0.0)
    assert np.allclose(b, beta, atol=2e-3)


def test_lasso_path_support_grows_as_penalty_falls(problem):
    X, y, off, _ = problem
    lams = G.lambda_grid(X, y, off, 1.0, 20)
    assert np.all(np.diff(lams) < 0)
    betas, ok = G.regularization_path(X, y, off, lams, 1.0)
    sizes = (np.abs(betas[:, 1:]) > 0).sum(axis=1)
    assert ok and sizes[0] == 0 and sizes[-1] >= 5 and sizes[-1] >= sizes[len(sizes) // 2]


def test_ridge_matches_scikit_learn(problem):
    X, y, off, _ = problem
    lam = 0.05
    beta, ok = G.fit_elastic_net(X, y, off, lam, 0.0)
    e = np.exp(off)
    sk = PoissonRegressor(alpha=lam * len(y) / e.sum(), tol=1e-12, max_iter=2000).fit(X[:, 1:], y / e, sample_weight=e)
    assert ok and np.allclose(np.r_[sk.intercept_, sk.coef_], beta, atol=1e-4)


def test_tiny_penalty_recovers_the_maximum_likelihood_estimate(problem):
    X, y, off, _ = problem
    mle, _ = fit_poisson_glm(X, y, off, ridge=0.0, tol=1e-13)
    ridge, _ = G.fit_elastic_net(X, y, off, 1e-9, 0.0)
    lasso, _ = G.fit_elastic_net(X, y, off, 1e-7, 1.0)
    assert np.allclose(ridge, mle, atol=1e-5) and np.allclose(lasso, mle, atol=1e-3)


def test_ridge_is_the_map_under_a_gaussian_prior(problem):
    X, y, off, _ = problem
    n, tau2 = len(y), 0.25
    def neg_log_posterior(b):                       # intercept: flat prior; others N(0, tau2)
        eta = X @ b + off
        return (np.exp(eta) - y * eta).sum() + (b[1:] @ b[1:]) / (2 * tau2)
    mode = optimize.minimize(neg_log_posterior, np.zeros(X.shape[1]), method="BFGS", options={"gtol": 1e-9}).x
    ridge, _ = G.fit_elastic_net(X, y, off, 1.0 / (n * tau2), 0.0)
    assert np.allclose(mode, ridge, atol=1e-4)


def test_lasso_is_the_map_under_a_laplace_prior(problem):
    X, y, off, _ = problem
    n, b_scale = len(y), 0.3
    def neg_log_posterior(b):                       # Laplace prior of scale b_scale on the non-intercept coefficients
        eta = X @ b + off
        return (np.exp(eta) - y * eta).sum() + np.abs(b[1:]).sum() / b_scale
    lam = 1.0 / (n * b_scale)
    lasso, _ = G.fit_elastic_net(X, y, off, lam, 1.0)
    # the lasso solution beats every random perturbation of the posterior objective
    rng = np.random.default_rng(0)
    f0 = neg_log_posterior(lasso)
    assert all(neg_log_posterior(lasso + 1e-3 * rng.normal(size=len(lasso))) >= f0 - 1e-9 for _ in range(200))


def test_effective_df_ridge_between_one_and_p_and_lasso_counts_nonzeros(problem):
    X, y, off, _ = problem
    p = X.shape[1]
    b0, _ = G.fit_elastic_net(X, y, off, 1e-9, 0.0)
    assert G.effective_df(X, b0, off, 1e-9, 0.0) == pytest.approx(p, abs=1e-3)
    b1, _ = G.fit_elastic_net(X, y, off, 1.0, 0.0)
    assert 1.0 < G.effective_df(X, b1, off, 1.0, 0.0) < p
    bl, _ = G.fit_elastic_net(X, y, off, 0.05, 1.0)
    assert G.effective_df(X, bl, off, 0.05, 1.0) == np.count_nonzero(bl)


def test_information_criteria_and_selection(problem):
    X, y, off, _ = problem
    lams = G.lambda_grid(X, y, off, 1.0, 15)
    betas, _ = G.regularization_path(X, y, off, lams, 1.0)
    aic, bic, df = G.information_criteria(X, y, off, betas, lams, 1.0)
    assert np.allclose(bic - aic, (np.log(len(y)) - 2.0) * df)
    i_aic, i_bic = G.select_index("AIC", lams, aic=aic, bic=bic), G.select_index("BIC", lams, aic=aic, bic=bic)
    assert df[i_bic] <= df[i_aic] + 1e-9                       # BIC never keeps more variables than AIC along a path
    cv = G.cv_curve(X, y, off, lams, 1.0, k=4, rng=np.random.default_rng(0))
    i_min, i_1se = G.select_index("CV", lams, cv=cv), G.select_index("CV-1se", lams, cv=cv)
    assert i_1se <= i_min and cv[0][i_1se] <= cv[0][i_min] + cv[1][i_min] + 1e-12


def test_support_metrics():
    truth = np.array([True, True, False, True, False, False])
    m = G.support_metrics(np.array([True, True, True, False, False, False]), truth)
    assert m["exact"] == 0.0 and m["fpr"] == pytest.approx(1 / 3) and m["fnr"] == 0.5 and m["size"] == 2.0   # intercept ignored
    assert G.support_metrics(truth, truth)["exact"] == 1.0


def test_sparse_oracle_has_a_third_of_zeros_and_sane_rates(problem):
    X, y, off, _ = problem
    e = np.exp(off)
    beta, support = G.sparse_oracle(X, y, e, np.random.default_rng(3))
    assert (~support).sum() == round((X.shape[1] - 1) / 3) and support[0]
    assert np.all(beta[~support] == 0.0) and np.all(beta[support] != 0.0)
    mu = e * np.exp(X @ beta)
    assert abs(mu.sum() / y.sum() - 1.0) < 0.05


def test_simulation_is_reproducible_and_independent_of_the_number_of_jobs(problem):
    X, y, off, _ = problem
    e = np.exp(off)
    beta, _ = G.sparse_oracle(X, y, e, np.random.default_rng(3))
    run = lambda jobs: G.simulate_selection(X, beta, e, 150, 4, np.random.default_rng(9), n_lambda=8, folds=3, n_jobs=jobs)
    a, b, c = run(1), run(1), run(2)
    for m in a:
        assert np.array_equal(a[m]["error"], b[m]["error"]) and np.allclose(a[m]["error"], c[m]["error"])
    assert set(a) == set(G.METHODS) and a["GLM (true support)"]["exact"].all()


def test_orthonormalize_columns_decorrelates_and_is_a_linear_map(problem):
    X = problem[0]
    Z, T = G.orthonormalize_columns(X)
    assert np.allclose(Z[:, 0], 1.0)
    assert np.allclose(Z[:, 1:].mean(axis=0), 0.0, atol=1e-10) and np.allclose(np.cov(Z[:, 1:].T, bias=True), np.eye(Z.shape[1] - 1))
    assert np.allclose(Z[:, 1:], (X[:, 1:] - X[:, 1:].mean(axis=0)) @ T)

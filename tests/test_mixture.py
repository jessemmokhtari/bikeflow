import numpy as np
import pytest

from bikeflow import mixture as X


@pytest.fixture(scope="module")
def sample():
    rng = np.random.default_rng(0)
    pi, mu, sigma = np.array([0.6, 0.4]), np.array([1.5, 3.0]), np.array([0.4, 0.7])
    comp = rng.choice(2, size=60_000, p=pi)
    y = rng.normal(mu[comp], sigma[comp])
    return y, pi, mu, sigma


def test_em_loglik_is_non_decreasing_and_recovers_the_mixture(sample):
    y, pi, mu, sigma = sample
    fit = X.em_lognormal_mixture(y, 2)
    assert np.all(np.diff(fit["loglik"]) >= -1e-9 * abs(fit["loglik"][-1]))
    assert np.allclose(fit["pi"], pi, atol=0.02) and np.allclose(fit["mu"], mu, atol=0.05) and np.allclose(fit["sigma"], sigma, atol=0.03)


def test_em_matches_scikit_learn_from_the_same_start(sample):
    from sklearn.mixture import GaussianMixture
    y, *_ = sample
    start = X.em_lognormal_mixture(y, 2, max_iter=1)
    fit = X.em_lognormal_mixture(y, 2, init=(start["pi"], start["mu"], start["sigma"]), tol=1e-13, max_iter=2000)
    gm = GaussianMixture(2, means_init=start["mu"][:, None], weights_init=start["pi"], precisions_init=(1 / start["sigma"] ** 2)[:, None, None],
                         tol=1e-12, max_iter=2000).fit(y[:, None])
    order = np.argsort(gm.means_[:, 0])
    assert np.allclose(fit["mu"], gm.means_[order, 0], atol=2e-3) and np.allclose(fit["pi"], gm.weights_[order], atol=2e-3)
    assert fit["loglik"][-1] / len(y) == pytest.approx(gm.score(y[:, None]), abs=1e-5)


def test_weighted_em_equals_unweighted_on_repeated_values():
    rng = np.random.default_rng(1)
    base = rng.normal(2.0, 0.8, 300)
    counts = rng.integers(1, 20, 300)
    y_rep = np.repeat(base, counts)
    a = X.em_lognormal_mixture(base, 2, weights=counts.astype(float), tol=1e-13)
    b = X.em_lognormal_mixture(y_rep, 2, tol=1e-13)
    assert a["loglik"][-1] == pytest.approx(b["loglik"][-1], rel=1e-9) and np.allclose(a["mu"], b["mu"], atol=1e-6)


def test_bic_selects_the_true_number_of_components(sample):
    y, *_ = sample
    bic = {K: X.mixture_bic(X.em_lognormal_mixture(y, K)["loglik"][-1], K, len(y)) for K in (1, 2, 3)}
    assert min(bic, key=bic.get) == 2 and bic[1] > bic[2]


def test_mixture_moments_and_survival_match_a_simulation(sample):
    _, pi, mu, sigma = sample
    rng = np.random.default_rng(2)
    n = 2_000_000
    comp = rng.choice(2, size=n, p=pi)
    x = np.exp(rng.normal(mu[comp], sigma[comp]))
    m, v = X.lognormal_mixture_moments(pi, mu, sigma)
    assert x.mean() == pytest.approx(m, rel=0.01) and x.var() == pytest.approx(v, rel=0.05)
    assert X.mixture_survival([30.0], pi, mu, sigma)[0] == pytest.approx((x > 30).mean(), abs=1e-3)


def test_total_moments_match_a_simulation_of_the_three_models():
    pi, mu, sigma = np.array([0.7, 0.3]), np.array([1.0, 2.0]), np.array([0.3, 0.5])
    M, S2, alpha, tau = 400.0, 400.0 * 30.0, 0.5, 0.04
    for model in X.FREQUENCY_MODELS:
        rng = np.random.default_rng(3)
        n = X.sample_counts(model, rng, 40_000, M, S2, alpha, tau)
        s = X.total_normal(rng, n, pi, mu, sigma)
        mean, var = X.total_moments(model, M, S2, alpha, tau, pi, mu, sigma)
        assert s.mean() == pytest.approx(mean, rel=0.01) and s.var() == pytest.approx(var, rel=0.05)


def test_gamma_approximation_of_the_count_matches_the_exact_sum_over_units():
    rng = np.random.default_rng(4)
    mu_units = rng.uniform(2.0, 30.0, 400)
    M, S2, alpha, tau = mu_units.sum(), (mu_units ** 2).sum(), 0.6, 0.03
    exact = X.counts_exact_units(rng, 6000, mu_units, alpha, tau)
    approx = X.sample_counts("nb+day", np.random.default_rng(5), 6000, M, S2, alpha, tau)
    assert approx.mean() == pytest.approx(exact.mean(), rel=0.01) and approx.std() == pytest.approx(exact.std(), rel=0.05)
    assert np.quantile(approx, 0.995) == pytest.approx(np.quantile(exact, 0.995), rel=0.02)


def test_normal_total_matches_the_exact_total_for_many_events():
    pi, mu, sigma = np.array([0.7, 0.3]), np.array([1.0, 2.0]), np.array([0.3, 0.5])
    counts = np.full(1500, 3000)
    exact = X.total_exact(np.random.default_rng(6), counts, pi, mu, sigma)
    normal = X.total_normal(np.random.default_rng(7), counts, pi, mu, sigma)
    assert normal.mean() == pytest.approx(exact.mean(), rel=0.003) and normal.std() == pytest.approx(exact.std(), rel=0.08)
    assert np.quantile(normal, 0.995) == pytest.approx(np.quantile(exact, 0.995), rel=0.005)


def test_tail_summary_of_a_known_distribution():
    rng = np.random.default_rng(8)
    s = rng.normal(100.0, 10.0, 200_000)
    t = X.tail_summary(s, 0.995, B=50, rng=np.random.default_rng(9))
    assert t["quantile"] == pytest.approx(100 + 2.5758 * 10, abs=0.3) and t["shortfall"] > t["quantile"]
    assert t["shortfall"] == pytest.approx(100 + 10 * 2.8914, abs=0.5)         # normal expected shortfall at 99.5%
    assert 0 < t["se_quantile"] < 0.5 and t["se_mean"] == pytest.approx(10 / np.sqrt(200_000), rel=0.02)


def test_simulate_totals_is_independent_of_the_number_of_jobs_and_matches_the_moments():
    pi, mu, sigma = np.array([0.7, 0.3]), np.array([1.0, 2.0]), np.array([0.3, 0.5])
    run = lambda jobs, exact: X.simulate_totals("nb+day", 300.0, 300.0 * 20, 0.4, 0.05, pi, mu, sigma, 1200, np.random.default_rng(10),
                                                exact=exact, n_jobs=jobs, chunk=300)
    (n1, s1), (n2, s2) = run(1, True), run(2, True)
    assert np.array_equal(n1, n2) and np.allclose(s1, s2)
    mean, var = X.total_moments("nb+day", 300.0, 300.0 * 20, 0.4, 0.05, pi, mu, sigma)
    assert s1.mean() == pytest.approx(mean, rel=0.03)
    _, approx = run(1, False)
    assert approx.mean() == pytest.approx(s1.mean(), rel=0.04)


def test_day_factor_variance_recovers_tau_and_is_floored_at_zero():
    rng = np.random.default_rng(11)
    n_days, per = 400, 300
    day = np.repeat(np.arange(n_days), per)
    mu = np.full(n_days * per, 20.0)
    g = rng.gamma(1 / 0.04, 0.04, n_days)
    y = rng.poisson(mu * np.repeat(g, per)).astype(float)
    assert X.day_factor_variance(y, mu, day, np.arange(n_days), 0.0) == pytest.approx(0.04, abs=0.008)
    y0 = rng.poisson(mu).astype(float)
    assert X.day_factor_variance(y0, mu, day, np.arange(n_days), 0.0) < 0.003

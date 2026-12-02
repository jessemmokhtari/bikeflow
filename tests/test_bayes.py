import numpy as np
import pytest
from scipy import integrate, stats

from bikeflow import bayes
from bikeflow import montecarlo as mc


# ------------------------------------------------------------------ conjugacy
def test_posterior_matches_numerical_bayes_rule():
    t, e, a, b = 7, 3.0, 2.0, 0.8
    grid = np.linspace(1e-6, 12, 200_001)
    unnorm = stats.poisson.pmf(t, grid * e) * stats.gamma.pdf(grid, a, scale=1 / b)
    post = unnorm / integrate.trapezoid(unnorm, grid)
    shape, rate = bayes.posterior_params(t, e, a, b)
    np.testing.assert_allclose(post, stats.gamma.pdf(grid, shape, scale=1 / rate), rtol=1e-4, atol=1e-8)
    assert integrate.trapezoid(grid * post, grid) == pytest.approx(bayes.posterior_mean(t, e, a, b), rel=1e-5)


def test_map_maximises_the_posterior_density_and_is_zero_when_density_decreases():
    t, e, a, b = 9, 4.0, 1.5, 0.5
    shape, rate = bayes.posterior_params(t, e, a, b)
    grid = np.linspace(1e-4, 8, 400_001)
    assert grid[np.argmax(stats.gamma.pdf(grid, shape, scale=1 / rate))] == pytest.approx(bayes.posterior_mode(t, e, a, b), abs=1e-3)
    assert bayes.posterior_mode(0, 5.0, 0.8, 0.5) == 0.0          # a + t <= 1: density decreasing


def test_posterior_mean_is_a_convex_combination_of_mle_and_prior_mean():
    t, e, a, b = np.array([0, 5, 400]), 10.0, 3.0, 2.0
    w = bayes.shrinkage_weight(e, b)
    np.testing.assert_allclose(bayes.posterior_mean(t, e, a, b), w * t / e + (1 - w) * a / b)
    assert (bayes.posterior_mean(t, e, a, b) - t / e)[0] > 0 > (bayes.posterior_mean(t, e, a, b) - t / e)[2]


# ------------------------------------------------------------------ priors
def test_shape_for_extreme_ratio_inverts_the_quantile_ratio():
    a = bayes.shape_for_extreme_ratio(2_942, 458)
    ratio = stats.gamma.ppf(1 - 0.5 / 458, a) / stats.gamma.ppf(0.5 / 458, a)
    assert ratio == pytest.approx(2_942, rel=1e-6)
    assert bayes.shape_for_extreme_ratio(1_000, 458) > a                 # a narrower prior for a smaller spread


def test_marginal_nll_is_the_negative_binomial_log_likelihood():
    rng = np.random.default_rng(0)
    t, e = rng.poisson(5, 50), 4.0
    a, b = 2.5, 0.7
    expected = -stats.nbinom.logpmf(t, a, b / (b + e)).sum()
    assert bayes.marginal_nll(np.log([a, b]), t, e) == pytest.approx(expected, rel=1e-10)


def test_empirical_bayes_recovers_the_prior():
    rng = np.random.default_rng(1)
    a, b, e = 2.0, 0.5, 10.0
    t = rng.poisson(rng.gamma(a, 1 / b, size=6_000) * e)
    for fit in (bayes.eb_fit(t, e), bayes.eb_moments(t, e)):
        assert fit[0] == pytest.approx(a, rel=0.15) and fit[1] == pytest.approx(b, rel=0.15)


# ------------------------------------------------------------------ calibration and Stein effect
def test_credible_intervals_are_calibrated_when_the_prior_is_true():
    rng = np.random.default_rng(2)
    a, b, e = 2.0, 0.5, 3.0
    lam = rng.gamma(a, 1 / b, size=40_000)
    t = rng.poisson(lam * e)
    lo, hi = bayes.credible_interval(t, e, a, b)
    assert ((lo <= lam) & (lam <= hi)).mean() == pytest.approx(0.95, abs=0.004)


def test_stein_effect_posterior_mean_beats_mle_in_total_squared_error():
    rng = np.random.default_rng(3)
    a, b, e, m = 2.0, 2.0, 2.0, 500
    lam = rng.gamma(a, 1 / b, size=(300, m))
    t = rng.poisson(lam * e)
    a_hat = np.array([bayes.eb_fit(r, e) for r in t])
    eb = (a_hat[:, [0]] + t) / (a_hat[:, [1]] + e)
    risk_mle = ((t / e - lam) ** 2).sum(axis=1).mean()
    risk_eb = ((eb - lam) ** 2).sum(axis=1).mean()
    assert risk_eb < 0.8 * risk_mle


# ------------------------------------------------------------------ prediction
def test_predictive_distribution_is_the_poisson_gamma_mixture():
    rng = np.random.default_rng(4)
    t, e, a, b, e_new = 12, 5.0, 2.0, 1.0, 7.0
    shape, rate = bayes.posterior_params(t, e, a, b)
    y = rng.poisson(rng.gamma(shape, 1 / rate, size=400_000) * e_new)
    k = np.arange(0, 80)
    pmf = np.exp(bayes.predictive_logpmf(k, t, e, a, b, e_new))
    assert pmf.sum() == pytest.approx(1.0, abs=1e-6)
    np.testing.assert_allclose(np.bincount(y, minlength=80)[:80] / y.size, pmf, atol=2e-3)
    lo, hi = bayes.predictive_interval(t, e, a, b, e_new)
    assert stats.nbinom.cdf(hi, *bayes.predictive_params(t, e, a, b, e_new)) >= 0.975


def test_plugin_prediction_fails_on_a_zero_count_but_predictive_does_not():
    assert bayes.plugin_logpmf(3, 0.0, 10.0) == -np.inf
    assert np.isfinite(bayes.predictive_logpmf(3, 0, 5.0, 1.0, 0.5, 10.0))
    assert bayes.plugin_interval(0.0, 10.0) == (0.0, 0.0)


# ------------------------------------------------------------------ Monte Carlo driver
def test_evaluate_bayes_returns_consistent_results():
    rng = np.random.default_rng(5)
    lam = rng.gamma(2.0, 1.0, size=80)
    kappa = 5.0
    out = mc.evaluate_bayes(lam, 4.0, 0.0, 60, rng, expert=(2.0, 1.0), e_new=24.0, alpha_eff_new=0.0)
    assert out["total_se"]["MLE"].shape == (60,) and out["coverage"]["Empirical Bayes"].shape == (80,)
    assert out["total_se"]["Empirical Bayes"].mean() < out["total_se"]["MLE"].mean()      # shrinkage helps
    assert out["coverage"]["Jeffreys prior"].mean() == pytest.approx(0.95, abs=0.03)
    pred = out["pred"]
    assert pred["Plug-in (MLE)"]["impossible outcomes"] > 0                                  # lam_hat = 0 cases
    assert pred["Predictive, empirical Bayes"]["impossible outcomes"] == 0
    assert pred["Predictive, empirical Bayes"]["log score (finite cases)"] <= pred["Oracle (true law)"]["log score (finite cases)"] + 1e-9
    assert mc.effective_alpha(1.9, kappa, 24.0) == pytest.approx(1.9 * kappa / 24.0)

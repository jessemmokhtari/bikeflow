import numpy as np
import pytest

from bikeflow import estimation as est


@pytest.fixture(scope="module")
def exposures():
    rng = np.random.default_rng(0)
    return rng.choice([3.0, 4.0, 5.0, 6.0], size=20_000)


def test_poisson_mle_closed_form_matches_numeric(exposures):
    rng = np.random.default_rng(1)
    y = rng.poisson(2.5 * exposures)
    closed = est.poisson_mle(y, exposures)
    numeric = float(np.exp(est.poisson_mle_numeric(y, exposures).x[0]))
    assert closed == pytest.approx(numeric, rel=1e-5)


def test_poisson_mle_is_consistent(exposures):
    rng = np.random.default_rng(2)
    y = rng.poisson(2.5 * exposures)
    assert est.poisson_mle(y, exposures) == pytest.approx(2.5, rel=0.02)


def test_loglik_is_maximal_at_mle(exposures):
    rng = np.random.default_rng(3)
    y = rng.poisson(1.2 * exposures)
    lam = est.poisson_mle(y, exposures)
    best = est.poisson_loglik(lam, y, exposures)
    assert best > est.poisson_loglik(lam * 1.01, y, exposures)
    assert best > est.poisson_loglik(lam * 0.99, y, exposures)


def test_nb_loglik_tends_to_poisson_when_alpha_small(exposures):
    rng = np.random.default_rng(4)
    y = rng.poisson(2.0 * exposures)
    assert est.nb_loglik(2.0, 1e-8, y, exposures) == pytest.approx(
        est.poisson_loglik(2.0, y, exposures), rel=1e-6
    )


def test_nb_mle_recovers_parameters(exposures):
    rng = np.random.default_rng(5)
    lam, alpha = 2.0, 0.8
    g = rng.gamma(1 / alpha, alpha, size=exposures.size)
    y = rng.poisson(lam * exposures * g)
    fit = est.nb_mle(y, exposures)
    assert fit.converged
    assert fit.lam == pytest.approx(lam, abs=4 * fit.se_lam)
    assert fit.alpha == pytest.approx(alpha, abs=4 * fit.se_alpha)


def test_nb_mom_close_to_truth(exposures):
    rng = np.random.default_rng(6)
    lam, alpha = 2.0, 0.8
    g = rng.gamma(1 / alpha, alpha, size=exposures.size)
    y = rng.poisson(lam * exposures * g)
    lam_hat, alpha_hat = est.nb_mom(y, exposures)
    assert lam_hat == pytest.approx(lam, rel=0.05)
    assert alpha_hat == pytest.approx(alpha, rel=0.15)


def test_nb_gradient_matches_finite_differences(exposures):
    from scipy.optimize import approx_fprime

    rng = np.random.default_rng(7)
    g = rng.gamma(1 / 0.8, 0.8, size=2_000)
    e = exposures[:2_000]
    y = rng.poisson(2.0 * e * g).astype(float)
    theta = np.log([2.3, 0.6])
    _, grad = est.nb_nll_grad(theta, y, e)
    num = approx_fprime(theta, lambda t: est.nb_nll_grad(t, y, e)[0], 1e-6)
    np.testing.assert_allclose(grad, num, rtol=1e-4)


def test_nb_mle_point_matches_nb_mle(exposures):
    rng = np.random.default_rng(8)
    g = rng.gamma(1 / 0.8, 0.8, size=exposures.size)
    y = rng.poisson(2.0 * exposures * g)
    lam, alpha, ok = est.nb_mle_point(y, exposures)
    full = est.nb_mle(y, exposures)
    assert ok
    assert lam == pytest.approx(full.lam, rel=1e-4)
    assert alpha == pytest.approx(full.alpha, rel=1e-4)


def test_pmf_mixtures_sum_to_one(exposures):
    k = np.arange(0, 400)
    assert est.poisson_pmf_mixture(k, 2.0, exposures).sum() == pytest.approx(1.0, abs=1e-9)
    assert est.nb_pmf_mixture(k, 2.0, 0.5, exposures).sum() == pytest.approx(1.0, abs=1e-6)


def test_invalid_inputs_raise():
    with pytest.raises(ValueError):
        est.poisson_mle([1, -1], [1.0, 1.0])
    with pytest.raises(ValueError):
        est.poisson_mle([1, 2], [1.0, 0.0])

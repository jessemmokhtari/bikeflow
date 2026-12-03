import numpy as np
import pytest

from bikeflow import biasvar as B
from bikeflow.risk import draw_responses


@pytest.fixture(scope="module")
def world():
    """Small synthetic world: 400 stations on [0, 1], exposure 1 to 4 hours, a smooth non-polynomial log-rate."""
    rng = np.random.default_rng(7)
    x = rng.uniform(0.0, 1.0, 400)
    e = rng.choice([1.0, 2.0, 4.0], size=400)
    g = lambda t: 0.8 + np.sin(2 * np.pi * np.asarray(t))
    return x, e, g, np.exp(g(x)) * e


def test_polynomial_basis_is_legendre_and_scaled():
    b = B.PolynomialBasis(3, 2.0, 6.0)
    P = b(np.array([2.0, 4.0, 6.0]))
    assert P.shape == (3, 4)
    assert np.allclose(P[:, 0], 1.0)
    assert np.allclose(P[:, 1], [-1.0, 0.0, 1.0])          # P1(z) = z
    assert np.allclose(P[:, 2], [1.0, -0.5, 1.0])          # P2(z) = (3 z^2 - 1) / 2


def test_spline_basis_partition_of_unity_and_size():
    b = B.SplineBasis(5, 0.0, 1.0)
    S = b(np.linspace(0, 1, 50))
    assert S.shape == (50, 7) and b.n_params == 7
    assert np.allclose(S.sum(axis=1), 1.0)


def test_make_bases_indexed_by_parameters():
    bases = B.make_bases(0.0, 1.0, max_df=13)
    assert sorted(bases["polynomial"]) == list(range(2, 14))
    assert sorted(bases["spline"]) == list(range(4, 14))
    assert all(b.n_params == p for fam in bases.values() for p, b in fam.items())


def test_best_in_class_has_no_bias_when_truth_is_in_the_class(world):
    x, e, _, _ = world
    g_poly = lambda t: 0.3 + 1.2 * np.asarray(t) - 0.9 * np.asarray(t) ** 2 + 0.5 * np.asarray(t) ** 3
    mu = e * np.exp(g_poly(x))
    xe = np.linspace(0.02, 0.98, 25)
    bias, _, f_c, ok = B.best_in_class_bias(B.PolynomialBasis(3, 0.0, 1.0), x, mu, e, xe, g_poly(xe))
    assert ok and np.max(np.abs(bias)) < 1e-6 and np.allclose(f_c, mu, rtol=1e-6)


def test_bias_shrinks_with_the_class_for_a_wiggly_truth(world):
    x, e, g, mu = world
    xe = np.linspace(0.02, 0.98, 25)
    b2 = [np.mean(B.best_in_class_bias(B.PolynomialBasis(d, 0.0, 1.0), x, mu, e, xe, g(xe))[0] ** 2)
          for d in (1, 3, 6, 9)]
    assert b2[0] > b2[1] > b2[2] > b2[3]


def test_bias_variance_identity():
    rng = np.random.default_rng(0)
    est = rng.normal(1.0, 0.3, size=(50, 4))
    g = np.array([1.0, 1.2, 0.5, 0.0])
    r = B.bias_variance(est, g)
    R = est.shape[0]
    # direct MSE = (mean - g)^2 + biased variance, exactly; the unbiased pieces differ only by the known corrections
    assert np.allclose(r["mse"], (est.mean(0) - g) ** 2 + est.var(0, ddof=0))
    assert np.allclose(r["bias2"] + r["var"] / R + r["var"] * (R - 1) / R, r["mse"])


def test_sandwich_matches_monte_carlo_variance_for_a_correct_class(world):
    x, e, g, mu = world
    b = B.SplineBasis(6, 0.0, 1.0)
    xe = np.array([0.1, 0.4, 0.7, 0.95])
    n, R = 300, 600
    sim = B.simulate_log_rate_estimates({"s": b}, x, mu, e, xe, n, R, np.random.default_rng(1), alpha=0.0)
    assert sim["s"]["failed"] == 0
    mc = B.bias_variance(sim["s"]["est"], g(xe))["var"]
    X = b(x)
    _, _, f_c, _ = B.best_in_class_bias(b, x, mu, e, xe, g(xe))
    th = B.sandwich_variance(X, mu, f_c, 0.0, n, b(xe))
    assert np.all(np.abs(mc / th - 1.0) < 0.25)


def test_sandwich_variance_grows_with_overdispersion(world):
    x, e, g, mu = world
    b = B.PolynomialBasis(4, 0.0, 1.0)
    xe = np.linspace(0.05, 0.95, 5)
    _, _, f_c, _ = B.best_in_class_bias(b, x, mu, e, xe, g(xe))
    v0 = B.sandwich_variance(b(x), mu, f_c, 0.0, 100, b(xe))
    v1 = B.sandwich_variance(b(x), mu, f_c, 0.5, 100, b(xe))
    assert np.all(v1 > v0)


def test_sandwich_variance_is_sum_of_noise_and_misfit_parts(world):
    x, e, g, mu = world
    b = B.PolynomialBasis(3, 0.0, 1.0)                       # a wrong class: the misfit part is positive
    xe = np.linspace(0.05, 0.95, 6)
    _, _, f_c, _ = B.best_in_class_bias(b, x, mu, e, xe, g(xe))
    args = (b(x), mu, f_c, 0.3, 200, b(xe))
    total = B.sandwich_variance(*args)
    noise = B.sandwich_variance(*args, include_misfit=False)
    misfit = B.sandwich_variance(*args, include_noise=False)
    assert np.all(misfit > 0) and np.allclose(total, noise + misfit)


def test_residual_dispersion_recovers_alpha():
    rng = np.random.default_rng(3)
    mu = rng.uniform(2.0, 20.0, 200_000)
    y = draw_responses(mu, 0.4, rng)
    assert B.residual_dispersion(y, mu) == pytest.approx(0.4, abs=0.02)
    assert B.residual_dispersion(rng.poisson(mu), mu) < 0.02


def test_true_log_rate_recovers_a_smooth_function(world):
    x, e, g, _ = world
    rng = np.random.default_rng(5)
    xs = rng.uniform(0, 1, 60_000)
    es = rng.choice([1.0, 2.0, 4.0], size=60_000)
    y = rng.poisson(es * np.exp(g(xs)))
    truth = B.TrueLogRate(xs, y, es, n_knots=8)
    grid = np.linspace(0.05, 0.95, 20)
    assert truth.converged and np.max(np.abs(truth(grid) - g(grid))) < 0.1


def test_selection_picks_the_cheapest_adequate_basis(world):
    x, e, g, mu = world
    bases = {"p3": B.PolynomialBasis(2, 0, 1), "p8": B.SplineBasis(6, 0, 1), "p12": B.SplineBasis(10, 0, 1)}
    params = {k: b.n_params for k, b in bases.items()}
    sim = B.simulate_log_rate_estimates(bases, x, mu, e, np.array([0.5]), 2000, 40, np.random.default_rng(2))
    pick = B.select_complexity(sim, params, "p12", 2000)
    assert (pick == "p3").mean() < 0.1                       # the sinusoid is far from a parabola
    assert set(pick) <= set(bases)


def test_simulation_is_reproducible(world):
    x, e, g, mu = world
    bases = {"s": B.SplineBasis(4, 0, 1)}
    run = lambda: B.simulate_log_rate_estimates(bases, x, mu, e, np.array([0.3, 0.6]), 100, 5,
                                                np.random.default_rng(11))["s"]["est"]
    assert np.array_equal(run(), run())

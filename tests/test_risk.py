import numpy as np
import pytest
import statsmodels.api as sm
from scipy import optimize, stats

from bikeflow import risk


@pytest.fixture
def toy():
    rng = np.random.default_rng(0)
    n = 400
    X = np.column_stack([np.ones(n), rng.normal(size=n), (rng.random(n) < 0.4).astype(float)])
    e = rng.choice([3.0, 4.0, 6.0], size=n)
    mu_star = e * np.exp(X @ np.array([0.8, 0.5, -0.4]))
    return X, e, mu_star, rng


def test_deviance_is_twice_loglik_gap_to_saturated_model():
    rng = np.random.default_rng(1)
    mu = rng.uniform(0.5, 9, 50)
    y = rng.poisson(mu)
    gap = 2 * (stats.poisson.logpmf(y, np.maximum(y, 1e-300)).sum() - stats.poisson.logpmf(y, mu).sum())
    assert risk.unit_deviance(y, mu).sum() == pytest.approx(gap, rel=1e-10)


def test_minimizing_deviance_gives_the_poisson_mle():
    rng = np.random.default_rng(2)
    e = rng.choice([3.0, 6.0], size=300)
    y = rng.poisson(2.5 * e)
    res = optimize.minimize_scalar(lambda lam: risk.unit_deviance(y, lam * e).sum(), bounds=(0.1, 10), method="bounded",
                                   options={"xatol": 1e-12})
    assert res.x == pytest.approx(y.sum() / e.sum(), abs=1e-6)


def test_other_losses_have_other_minimisers():
    rng = np.random.default_rng(3)
    e = rng.choice([3.0, 6.0], size=500)
    y = rng.poisson(rng.gamma(2.0, 1.0, size=500) * e)  # overdispersed
    lam_dev = y.sum() / e.sum()
    lam_se = (y * e).sum() / (e**2).sum()
    assert lam_se != pytest.approx(lam_dev, rel=1e-3)
    assert risk.losses(y, lam_se * e)["squared_error"] < risk.losses(y, lam_dev * e)["squared_error"]
    assert risk.losses(y, lam_dev * e)["deviance"] < risk.losses(y, lam_se * e)["deviance"]


def test_event_logloss_matches_definition():
    y = np.array([0, 3])
    mu = np.array([0.7, 2.0])
    expected = np.array([0.7, -np.log(1 - np.exp(-2.0))])
    assert risk.event_logloss(y, mu) == pytest.approx(expected)


def test_irls_matches_statsmodels(toy):
    X, e, mu_star, rng = toy
    y = rng.poisson(mu_star)
    beta, ok = risk.fit_poisson_glm(X, y, np.log(e))
    ref = sm.GLM(y, X, family=sm.families.Poisson(), offset=np.log(e)).fit()
    assert ok
    assert beta == pytest.approx(ref.params, abs=1e-5)


def test_best_in_class_matches_moments_and_pythagoras(toy):
    X, e, mu_star, rng = toy
    X_small = X[:, :2]  # misspecified class (drops the binary covariate)
    off = np.log(e)
    beta_c, f_c, ok = risk.best_in_class(X_small, mu_star, off)
    assert ok
    assert X_small.T @ (mu_star - f_c) == pytest.approx(np.zeros(2), abs=1e-5)
    # any member of the class satisfies d(mu*, m) = d(mu*, f_c) + d(f_c, m)
    for _ in range(5):
        m = risk.predict_mean(X_small, beta_c + rng.normal(scale=0.1, size=2), off)
        left = risk.excess_deviance(mu_star, m)
        right = risk.excess_deviance(mu_star, f_c) + risk.excess_deviance(f_c, m)
        assert left == pytest.approx(right, rel=1e-9)


def test_excess_risk_is_zero_at_the_oracle_and_positive_elsewhere(toy):
    _, _, mu_star, _ = toy
    assert risk.excess_deviance(mu_star, mu_star) == pytest.approx(0.0, abs=1e-12)
    assert risk.excess_deviance(mu_star, 1.2 * mu_star) > 0


def test_excess_deviance_equals_difference_of_expected_deviances(toy):
    X, e, mu_star, rng = toy
    mu_hat = 1.3 * mu_star
    # large number of draws: E[dev(Y, mu_hat)] - E[dev(Y, mu*)]
    draws = rng.poisson(np.broadcast_to(mu_star, (4000, len(mu_star))))
    diff = (risk.unit_deviance(draws, mu_hat) - risk.unit_deviance(draws, mu_star)).mean()
    assert diff == pytest.approx(risk.excess_deviance(mu_star, mu_hat), rel=0.02)


def test_theoretical_estimation_error_reduces_to_p_over_n(toy):
    X, e, mu_star, _ = toy
    assert risk.theoretical_estimation_error(X, mu_star, mu_star, 0.0, 100) == pytest.approx(X.shape[1] / 100)


def test_overdispersed_draws_have_the_right_variance():
    rng = np.random.default_rng(4)
    mu = np.full(200_000, 5.0)
    y = risk.draw_responses(mu, 0.4, rng)
    assert y.mean() == pytest.approx(5.0, rel=0.01)
    assert y.var() == pytest.approx(5.0 + 0.4 * 25.0, rel=0.03)


def test_simulated_estimation_error_matches_theory_in_a_correct_class(toy):
    X, e, mu_star, _ = toy
    rng = np.random.default_rng(5)
    n, R = 200, 300
    out = risk.simulate_excess_risk({"full": X}, mu_star, e, n, R, rng)["full"]
    assert out["approx"] == pytest.approx(0.0, abs=1e-10)
    theory = risk.theoretical_estimation_error(X, mu_star, out["f_c"], 0.0, n)
    se = out["estimation"].std(ddof=1) / np.sqrt(R)
    assert abs(out["estimation"].mean() - theory) < 4 * se + 0.05 * theory
    # Pythagoras: total = approx + d(f_c, mu_hat) replication by replication
    assert out["total"] == pytest.approx(out["approx"] + out["pythag"], rel=1e-5, abs=1e-8)
    assert out["failed"] == 0


def test_designer_classes_are_nested():
    import pandas as pd

    rng = np.random.default_rng(7)
    n = 600
    u = pd.DataFrame({
        "slot": pd.Categorical(rng.choice(["a", "b", "c"], n), categories=["a", "b", "c"], ordered=True),
        "day_of_week": pd.Categorical(rng.choice(["Mon", "Tue", "Wed"], n), categories=["Mon", "Tue", "Wed"], ordered=True),
        "weekend": rng.random(n) < 0.3,
        "holiday": rng.random(n) < 0.1,
        "day_of_month": rng.integers(1, 31, n),
        "dist_centre_km": rng.gamma(2.0, 3.0, n),
        "n_stations_500m": rng.integers(0, 40, n),
        "lat": rng.normal(40.7, 0.05, n),
        "lng": rng.normal(-73.95, 0.05, n),
    })
    mats = risk.Designer(u).matrices()
    assert list(mats) == risk.MODEL_ORDER
    for name, M in mats.items():
        assert np.linalg.matrix_rank(M) == M.shape[1], f"{name} has redundant columns"
    for small, big in zip(risk.MODEL_ORDER[:-1], risk.MODEL_ORDER[1:]):
        A, B = mats[small], mats[big]
        assert np.linalg.matrix_rank(np.hstack([A, B])) == np.linalg.matrix_rank(B), f"{small} not inside {big}"
        assert A.shape[1] <= B.shape[1]


def test_independent_columns_drops_exact_redundancy():
    rng = np.random.default_rng(8)
    a, b = rng.normal(size=(2, 50))
    X = np.column_stack([a, b, a + b, np.ones(50), 2 * a - b])
    keep = risk.independent_columns(X)
    assert len(keep) == 3
    assert np.linalg.matrix_rank(X[:, keep]) == np.linalg.matrix_rank(X)

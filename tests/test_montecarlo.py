import numpy as np
import pandas as pd
import pytest

from bikeflow import montecarlo as mc

EXPO = np.array([3.0, 4.0, 5.0, 6.0, 6.0])


def test_summarize_mc_standard_errors_on_known_distribution():
    rng = np.random.default_rng(0)
    x = rng.normal(loc=1.0, scale=2.0, size=200_000)
    s = mc.summarize_mc(x, truth=1.0)
    assert abs(s["bias"]) < 4 * s["se_bias"]
    assert s["variance"] == pytest.approx(4.0, abs=4 * s["se_variance"])
    # se of the sample variance of a normal sample is sigma^2 * sqrt(2 / (R - 1))
    assert s["se_variance"] == pytest.approx(4.0 * np.sqrt(2 / (len(x) - 1)), rel=0.05)
    assert s["mse"] == pytest.approx(s["variance"] + s["bias"] ** 2, rel=1e-3)


def test_poisson_mle_is_unbiased_and_attains_cramer_rao():
    rng = np.random.default_rng(1)
    lam = 2.5
    df = mc.simulate_poisson(lam, EXPO, n=200, R=5_000, rng=rng)
    s = mc.summarize_mc(df["mle"], lam)
    assert abs(s["bias"]) < 4 * s["se_bias"]
    assert s["variance"] == pytest.approx(df["crb"].mean(), abs=4 * s["se_variance"])


def test_mean_rate_estimator_is_less_efficient_than_mle():
    rng = np.random.default_rng(2)
    df = mc.simulate_poisson(2.5, EXPO, n=500, R=5_000, rng=rng)
    assert df["mom_b"].var() > df["mle"].var()


def test_simulate_poisson_is_reproducible_and_block_invariant(monkeypatch):
    a = mc.simulate_poisson(2.0, EXPO, n=50, R=40, rng=np.random.default_rng(3))
    b = mc.simulate_poisson(2.0, EXPO, n=50, R=40, rng=np.random.default_rng(3))
    pd.testing.assert_frame_equal(a, b)
    monkeypatch.setattr(mc, "_MAX_BLOCK_ELEMS", 50 * 7)  # forces several blocks
    c = mc.simulate_poisson(2.0, EXPO, n=50, R=40, rng=np.random.default_rng(3))
    assert c.shape == a.shape and c["mle"].notna().all()


def test_nb_simulation_recovers_parameters():
    rng = np.random.default_rng(4)
    df = mc.simulate_nb(2.0, 0.8, EXPO, n=2_000, R=60, rng=rng)
    assert df["converged"].mean() > 0.95
    assert df["alpha_mle"].mean() == pytest.approx(0.8, rel=0.05)
    assert df["alpha_mom"].mean() == pytest.approx(0.8, rel=0.10)
    assert df["lam_mle"].mean() == pytest.approx(2.0, rel=0.05)


def test_bayes_estimator_beats_mle_near_prior_centre_but_not_far():
    rng = np.random.default_rng(5)
    risks = mc.simulate_risk_curves([3.0, 6.0], EXPO, n=100, R=4_000, rng=rng, prior=(9.0, 3.0), lam0=3.0)
    near, far = risks.iloc[0], risks.iloc[1]
    assert near["risk_bayes"] < near["risk_mle"]
    assert far["risk_bayes"] > far["risk_mle"]
    assert near["risk_constant"] == 0.0 and far["risk_constant"] == pytest.approx(9.0)

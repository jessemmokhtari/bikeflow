import numpy as np
import pytest
from scipy import stats

from bikeflow import estimation as est
from bikeflow import inference as inf
from bikeflow import montecarlo as mc

EXPO = np.array([3.0, 4.0, 5.0, 6.0, 6.0])


# ------------------------------------------------------------------ equidispersion test
def test_score_sign_matches_numerical_derivative_of_alpha():
    rng = np.random.default_rng(0)
    e = rng.choice(EXPO, 400)
    for y in (rng.poisson(2.0 * e), rng.poisson(2.0 * e * rng.gamma(2.0, 0.5, 400))):
        lam = y.sum() / e.sum()
        h = 1e-4
        num = (est.nb_loglik(lam, h, y, e) - est.poisson_loglik(lam, y, e)) / h
        assert np.sign(num) == np.sign(inf.alpha_score_at_poisson(y, e))


def test_lrt_is_zero_for_underdispersed_data_and_large_for_overdispersed():
    rng = np.random.default_rng(1)
    e = rng.choice(EXPO, 2_000)
    y_under = np.round(2.0 * e + rng.normal(0, 0.1, 2_000)).clip(0)   # variance far below the mean
    assert inf.lrt_poisson_vs_nb(y_under, e) == 0.0
    y_over = rng.poisson(2.0 * e * rng.gamma(1.0, 1.0, 2_000))
    assert inf.lrt_poisson_vs_nb(y_over, e) > 100


def test_mixture_critical_value_and_pvalue():
    assert inf.LRT_CRIT_MIXTURE_5 == pytest.approx(2.7055, abs=1e-3)
    assert inf.LRT_CRIT_NAIVE_5 == pytest.approx(3.8415, abs=1e-3)
    assert inf.lrt_pvalue(inf.LRT_CRIT_MIXTURE_5) == pytest.approx(0.05, abs=1e-6)
    assert inf.lrt_pvalue(0.0) == 1.0
    assert inf.lrt_mixture_cdf(0.0) == pytest.approx(0.5)


def test_lrt_null_distribution_has_point_mass_one_half_and_correct_size():
    rng = np.random.default_rng(2)
    s = mc.simulate_lrt_null(2.5, EXPO, n=300, R=1_500, rng=rng)
    assert (s == 0).mean() == pytest.approx(0.5, abs=0.05)
    assert (s > inf.LRT_CRIT_MIXTURE_5).mean() == pytest.approx(0.05, abs=0.02)
    assert (s > inf.LRT_CRIT_NAIVE_5).mean() < 0.04      # the naive chi2_1 test is conservative


# ------------------------------------------------------------------ intervals
def test_garwood_matches_textbook_values():
    lo, hi = inf.poisson_intervals(10, 1.0)["Exact (Garwood)"]
    assert lo[0] == pytest.approx(4.7954, abs=1e-3)
    assert hi[0] == pytest.approx(18.3904, abs=1e-3)


def test_lr_interval_endpoints_have_the_target_deviance():
    t, E = np.array([7.0, 120.0]), np.array([3.0, 40.0])
    lam = t / E
    lo, hi = inf.poisson_intervals(t, E)["Likelihood ratio"]
    c = stats.chi2.ppf(0.95, 1)
    for x in (lo, hi):
        dev = 2 * (t * np.log(lam / x) - E * (lam - x))
        np.testing.assert_allclose(dev, c, rtol=1e-6)
    assert (lo < lam).all() and (hi > lam).all()


def test_intervals_handle_zero_count_and_agree_for_large_counts():
    iv = inf.poisson_intervals(0, 5.0)
    assert iv["Exact (Garwood)"][0][0] == 0 and iv["Likelihood ratio"][0][0] == 0
    big = inf.poisson_intervals(1e6, 4e5)
    for name in ("Likelihood ratio", "Exact (Garwood)"):
        np.testing.assert_allclose(big[name][0], big["Wald"][0], rtol=1e-4)
        np.testing.assert_allclose(big[name][1], big["Wald"][1], rtol=1e-4)


def test_garwood_is_conservative_and_corrections_fix_overdispersed_coverage():
    rng = np.random.default_rng(3)
    pois = mc.coverage_summary(mc.simulate_interval_inputs(0.3, 0.0, EXPO, 20, 6_000, rng), 0.3)
    assert pois.loc["Exact (Garwood)", "coverage"] >= 0.95 - 3 * pois.loc["Exact (Garwood)", "se"]
    nb = mc.coverage_summary(mc.simulate_interval_inputs(2.0, 1.5, EXPO, 400, 4_000, rng), 2.0)
    assert nb.loc["Wald", "coverage"] < 0.5                       # Poisson intervals fail badly
    assert nb.loc["Sandwich Wald", "coverage"] == pytest.approx(0.95, abs=0.03)
    assert nb.loc["Quasi-Poisson Wald", "coverage"] == pytest.approx(0.95, abs=0.03)


# ------------------------------------------------------------------ multiple testing
P_EXAMPLE = np.array([0.001, 0.008, 0.039, 0.041, 0.042, 0.06, 0.074, 0.205, 0.212, 0.216])


def test_bonferroni_and_bh_on_a_textbook_example():
    assert inf.bonferroni_reject(P_EXAMPLE, 0.05).sum() == 1     # threshold 0.005
    assert inf.bh_reject(P_EXAMPLE, 0.05).sum() == 2             # p_(i) <= i * 0.005 holds up to i = 2


def test_bh_is_invariant_to_order_and_rows_are_independent():
    rng = np.random.default_rng(4)
    perm = rng.permutation(len(P_EXAMPLE))
    np.testing.assert_array_equal(inf.bh_reject(P_EXAMPLE)[0][perm], inf.bh_reject(P_EXAMPLE[perm])[0])
    two = inf.bh_reject(np.vstack([P_EXAMPLE, np.full(10, 0.5)]))
    assert two[0].sum() == 2 and two[1].sum() == 0


def test_bh_controls_fdr_and_bonferroni_controls_fwer_under_the_null():
    rng = np.random.default_rng(5)
    p = rng.uniform(size=(3_000, 100))
    none = np.zeros(100, dtype=bool)
    assert inf.rejection_metrics(inf.bonferroni_reject(p), none)["FWER"] <= 0.05 + 0.01
    assert inf.rejection_metrics(inf.bh_reject(p), none)["FDR"] <= 0.05 + 0.01
    assert inf.rejection_metrics(p <= 0.05, none)["FWER"] > 0.9        # no correction: FWER explodes


def test_rejection_metrics_counts():
    reject = np.array([[True, True, False, False], [False, False, False, True]])
    is_alt = np.array([True, False, False, True])
    m = inf.rejection_metrics(reject, is_alt)
    assert m["FWER"] == 0.5 and m["FDR"] == pytest.approx(0.25)    # replication 1: V=1,R=2 ; replication 2: V=0
    assert m["power"] == pytest.approx(0.5)                         # S/m1 = 1/2 and 1/2


def test_moment_matched_pvalue_reduces_to_poisson_and_is_sensible():
    t, mean = np.array([90, 100, 130]), np.full(3, 100.0)
    np.testing.assert_allclose(inf.nb_moment_matched_pvalue(t, mean, mean), inf.poisson_two_sided_pvalue(t, mean))
    p = inf.nb_moment_matched_pvalue(t, mean, np.full(3, 400.0))      # variance 4x the mean: wider law
    assert p[1] > 0.9                      # t = mean: no evidence
    assert 0.10 < p[2] < 0.25              # t = mean + 1.5 sd (a normal law would give 0.134, skewness adds a little)
    tails = [0, 2]                         # at the centre the Poisson p-value is capped at 1
    assert (p[tails] > inf.poisson_two_sided_pvalue(t, mean)[tails]).all()   # wider law, larger tail p-values


def test_multiplicity_simulation_size_and_power():
    rng = np.random.default_rng(6)
    e_groups = np.tile(EXPO, (60, 8))                              # 60 groups of 40 units
    alt = np.arange(6)
    null = mc.simulate_multiplicity(e_groups, 2.0, 0.0, 0.0, [], R=300, rng=rng)
    assert set(null) == {"Poisson exact test", "NB z-test", "Moment-matched NB test"}
    assert all(v.shape == (300, 60) for v in null.values())
    assert (null["Poisson exact test"] <= 0.05).mean() < 0.05 + 0.01      # exact test is conservative or exact
    assert (null["NB z-test"] <= 0.05).mean() == pytest.approx(0.05, abs=0.015)
    alt_p = mc.simulate_multiplicity(e_groups, 2.0, 0.0, 0.3, alt, R=300, rng=rng)
    assert (alt_p["Poisson exact test"][:, alt] <= 0.05).mean() > 0.9     # a +30% effect is detected
    over = mc.simulate_multiplicity(e_groups, 2.0, 1.5, 0.0, [], R=300, rng=rng)
    assert (over["Poisson exact test"] <= 0.05).mean() > 0.5              # the Poisson test is badly anti-conservative
    for k in ("NB z-test", "Moment-matched NB test"):
        assert (over[k] <= 0.05).mean() == pytest.approx(0.05, abs=0.03)  # the corrected tests are valid

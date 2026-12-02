# Milestone 1 note: from a Poisson model to calibrated uncertainty (Steps 1 to 5)

Jessem Mokhtari, Yacine Hachicha. Citi Bike (New York), June 2022.
Every number below is produced by the notebooks in `notebooks/` (fixed seeds, reported in each notebook).

## 1. Question, data and model

**Question.** How many departures does a station have in a time slot, and how sure can we be of what we say about it
(a rate, a ranking of stations, a forecast)?

**Data.** 3,343,914 raw trips (4 CSV files of the official archive) become, after three cleaning filters,
**233,550 units** = 1,557 stations x 30 days x 5 slots (night, morning peak, midday, evening peak, evening).
Each unit has a count $Y_i$ and an exposure $e_i$ (slot length, 3 to 6 hours). Sources, licence and data dictionary
are in `docs/data_sheet.md`.

**Descriptive facts (Step 1).** 14.1% of the units are empty, the mean count is 14.3 and the variance 451,
a **variance-to-mean ratio of 31**. The rate changes by a factor of about 11 between night and evening peak and by a
factor of about 12 between central and peripheral stations.

**Working model.** $Y_i \sim \text{Poisson}(\lambda e_i)$: independent units, a rate $\lambda$ per hour, proportional
exposure. It is deliberately simple: it is the reference against which every later result is judged.
The sufficient statistic is the pair (total count, total exposure), and the rate estimate is $\hat\lambda=\sum Y_i/\sum e_i$.

## 2. Method: reference world first

For each step the same protocol was applied, so that conclusions come from evidence and not from the code looking
plausible:

1. write the **reference world** (the simulation model) before the estimator;
2. one `numpy.random.default_rng(seed)` per experiment, seed printed;
3. report **Monte Carlo standard errors** next to every estimate, and count a difference as real only when it exceeds them;
4. compare with the **theory** whenever a closed form exists (Cramer-Rao bound, mixture null law, exact risk);
5. unit-test the closed forms, then run the simulation (43 tests, continuous integration on GitHub).

Two worlds are used throughout: a **Poisson world** (the model is true) and an **overdispersed world** (negative
binomial with $\alpha=1.94$, matching the data). Comparing the two shows what each method does when its assumptions fail.

## 3. Estimation (Steps 2 and 3)

| Estimator | $\hat\lambda$ (per station-hour) | $\hat\alpha$ | se($\hat\lambda$) |
|---|---|---|---|
| Poisson MLE (= MoM, total counts / total exposure) | 2.982 | - | 0.0016 |
| Poisson MoM, mean of unit rates | 3.268 | - | 0.0017 (not efficient) |
| Negative binomial, moments | 2.982 | 2.096 | - |
| Negative binomial, MLE | 3.256 | 1.940 | 0.0096 |

**On the data.** The Pearson dispersion statistic is 35 (it is 1 under Poisson). The Poisson model predicts
$P(Y=0)\approx 3\times10^{-5}$ while 14.1% of units are empty; the negative binomial predicts 17.4%. The negative
binomial wins decisively (AIC 1.69M against 6.32M). Fitting inside each slot lowers $\alpha$ from 1.94 to between 1.37
and 1.69, so part of the overdispersion is explained heterogeneity.

**Monte Carlo properties (R = 5,000).**

- The **Poisson MLE is unbiased and efficient**: $|\text{bias}|/\text{se}_{MC}\le 1.5$ at every sample size; the ratio of
  variance to the Cramer-Rao bound is between 0.97 and 1.03, within 1.7 Monte Carlo errors of 1. It is asymptotically
  normal already at $n=200$.
- The mean of the unit rates loses efficiency: variance 7 to 8% above the MLE, matching the theoretical 1.072.
- For the **dispersion $\alpha$, the MLE clearly beats the method of moments** at every $n$: at $n=50$ the MSE is
  0.158 against 0.424. The ratio *grows* with $n$ (2.7 to 3.9): the moment estimator is asymptotically inefficient,
  because it relies on fourth moments of heavy-tailed counts. It is also biased downward (-7.5% at $n=50$).
  None of the 21,000 likelihood optimisations failed to converge.
- **Decision theory** ($n=20$, informative prior): no estimator is best everywhere. The Bayes estimator has 21% lower
  risk than the MLE at the prior mean and the lowest Bayes risk, but its maximum risk on $[1,5]$ is 78% higher. The
  MLE has the smallest maximum risk (0.052).

Figures: `step2_fit_pmf.png`, `step3_poisson_bias_var_mse.png`, `step3_negbin_alpha_bias_var_mse.png`, `step3_risk_curves.png`.

## 4. Tests and intervals (Step 4)

**Is the data Poisson?** The likelihood-ratio statistic of Poisson against negative binomial is 4,626,544 against a
critical value of 2.706: rejected. The test's null law is a boundary mixture $\tfrac12\delta_0+\tfrac12\chi^2_1$,
checked by simulation (size 4.7%, 5.3%, 4.6% for $n=1000$, 5000, full size). The naive $\chi^2_1$ value has a true size of
only 2.2% to 2.9%.

**Confidence intervals for $\lambda$.** On the data, Wald, likelihood ratio and Garwood give the same interval
$[2.979, 2.986]$. They differ only for small counts (Wald covers 92.1% at $n=5$ in the low-rate world, likelihood ratio
94.5%, Garwood 96.9%). The practical issue is elsewhere:

> **In the overdispersed world all three Poisson intervals cover 26% at every sample size**, as predicted by
> $P(|Z|<1.96/\sqrt{31.5})=27\%$, and the width is about 5.6 times too small. More data do not help.

Quasi-Poisson and sandwich intervals repair this (94% to 95% from $n=200$). The honest interval for the June average
rate, accounting for day-to-day variation, is **[2.86, 3.10]**, 37 times wider than the Poisson one, and probably
still slightly narrow with only 30 days.

**Multiplicity (1,557 stations).**

| Procedure | Controls | Result (Monte Carlo, R = 1,000) |
|---|---|---|
| No correction | nothing | false-positive probability 100% under the global null; FDR 0.52 |
| Bonferroni | FWER | 0.058 to 0.065 (target 0.05), but power 0.20 |
| Benjamini-Hochberg | FDR | 0.047 to 0.052, power 0.54 (2.7 times Bonferroni) |

A correction cannot repair an invalid test: the Poisson test rejects almost everything in the overdispersed world, and
a normal $z$-test with estimated $\alpha$ still gives a Bonferroni FWER of **0.209**. The negative binomial law
matched on the same two moments restores 0.058. On the real data, 86% of stations differ from the fleet rate under
the valid tests (BH), and 1,107 survive Bonferroni: this reflects real heterogeneity, not false discoveries.

Figures: `step4_lrt_null.png`, `step4_coverage.png`, `step4_multiplicity.png`.

## 5. Bayesian inference (Step 5)

**Priors.** Station rates $\lambda_j\sim\text{Gamma}(a,b)$, conjugate to the Poisson, so the posterior is
$\text{Gamma}(a+T_j,\,b+E_j)$ and the posterior mean is a weighted average of the MLE and the prior mean with weight
$w=E_j/(E_j+b)$ on the data.

- **Expert prior**, from the literature and not from the data: Gamma(1.12, 0.47), mean 2.40 departures per
  station-hour (21 million trips in 2019 over about 1,000 stations), shape fixed by the 29 to 85,314 spread of
  Chicago bike stations (Gervini and Khanal, arXiv:1802.04755).
- **Empirical Bayes**: Gamma(0.90, 0.30) from the marginal likelihood.

**On the real data the prior is irrelevant.** With 720 hours per station the prior is worth 0.3 to 0.5 hours of data,
so $w\ge 0.9994$: the median shift of the posterior mean is 0.03% and the 99th percentile 2%. Only stations with a handful of
departures move.

**Forecasting the next real week** from the first $D$ days: shrinkage does **not** improve point forecasts (MSE ratio to
the MLE 1.018, 1.007, 1.001, 0.998 for $D=1,3,7,14$; complete pooling is 6 to 23 times worse). The posterior predictive
improves the log score (-9.0 against -38.7 with one day of history, as the plug-in assigns probability 0 to 1.6% of the
observed weeks) but its 95% intervals cover only 57% to 71% of the weeks.

**Monte Carlo calibration** (R = 1,000 per setting).

| Question | Poisson world | Overdispersed world |
|---|---|---|
| Coverage of 95% credible intervals, averaged over stations | 95.0% | **about 40%** (14% to 16% for the busiest decile) |
| Total squared error, EB / MLE (6 h to 720 h of data) | 0.955 to 0.9996 | 0.963 at 6 h (expert prior: 0.862) |
| Coverage of the 95% predictive interval for a new week | 95.2% to 95.4% (plug-in: 28% at 6 h) | 40% (plug-in 7% to 37%) |

**Stein effect.** Shrinking all stations together reduces total squared error by 4.5% at 6 hours of data, an
advantage that vanishes with more data. It is *better on average, not for everybody*: the three lowest-rate deciles lose
(+41%, +12%, +3% at 6 h). Under the Poisson-normalised loss, empirical Bayes is even worse than the MLE (ratio 1.14),
so the classical dominance results do not carry over automatically to every Bayes estimator under a mismatched prior.

Figures: `step5_priors.png`, `step5_shrinkage_full_month.png`, `step5_coverage_by_decile.png`,
`step5_stein_by_decile.png`, `step5_predictive_examples.png`.

## 6. What the five steps say together

1. **Point estimates are not the problem.** The MLE reaches the Cramer-Rao bound, and with a month of data the prior
   changes nothing. The Poisson rate of 2.98 departures per station-hour is estimated precisely under the model.
2. **Uncertainty is the problem.** Every Poisson-based statement (intervals, tests, credible intervals, forecasts)
   is far too narrow for this system: coverage 26% to 40% instead of 95%, with no improvement as data grow.
   The overdispersion lives in the units (day-to-day and hour-to-hour variation) and cannot be averaged out by collecting more
   units of the same kind.
3. **Neither a correction nor a prior repairs a wrong likelihood.** Bonferroni and BH fix the multiplicity, shrinkage
   fixes the noise of small samples, and only a model with extra-Poisson variation (negative binomial, covariates,
   day effects) fixes the calibration.
4. **Method choice matters when data are scarce, and only then.** Wald, likelihood ratio and Garwood, MLE and Bayes,
   plug-in and predictive all agree at full size. They separate at small counts, where the likelihood-ratio interval
   and the posterior predictive are the reliable ones.

**Consequence for the next steps.** The covariates (slot, centrality, day of week, holiday) must enter the model so
that the heterogeneity measured here is explained instead of absorbed into $\alpha$. The Poisson GLM with a
negative binomial or quasi-Poisson correction (Step 9) is the planned repair, and Steps 6 to 8 build the
loss-based tools (empirical risk, deviance, regularisation) to compare candidate models fairly.

## 7. Limits and honesty

- Simulated true rates are the estimated station rates, including **stations opened during June whose exposure is
  overstated** (all stations get 720 hours). This understates their rate.
- Days are treated as independent in the overdispersed world, so dependence within a day is understated. Cluster-robust
  intervals measure its cost on the data.
- The effect size (3.5 standard errors) and the 5% proportion of alternatives in the multiplicity study are design
  choices; real station effects are continuous.
- The Gamma prior fits the distribution of station rates poorly (too much mass on tiny rates); a log-normal prior would
  suit better and was not tested. The expert prior uses an annual 2019 mean and an interpolated station count
  (900 to 1,100 stations give 2.2 to 2.7).
- With only 30 days, any interval that accounts for day-to-day variation is itself uncertain.
- The optional **hierarchical model in PyMC** (bonus of Step 5) is not done.

## 8. Reproducibility

```bash
make install && make data && make test && make notebooks
```

Notebooks run in order `01` to `05` (about 223 s, 400 s and 200 s of simulation for Steps 3, 4 and 5). Seeds: 3001 to
3003, 4000 to 4004, 5001 and 5002. Raw data are downloaded by `scripts/download_data.py` and never committed.

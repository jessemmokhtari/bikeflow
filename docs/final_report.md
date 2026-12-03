# Inference and Monte Carlo on real data: how many bikes leave a station, and how sure are we?

Jessem Mokhtari, Yacine Hachicha. Citi Bike (New York), June 2022. Final report (Steps 1 to 12).
Every number comes from the notebooks `01` to `11` in `notebooks/` (fixed seeds, reported in each notebook); the
modules are in `src/bikeflow/` (117 unit tests). Rerun everything with `make install && make data && make test && make notebooks`.

## 1. Summary for a decision-maker

We study 3,343,914 Citi Bike trips of June 2022, aggregated into 233,550 *units* (1,557 stations x 30 days x 5 time
slots), each with a count of departures $Y_i$ and an exposure $e_i$ (hours). Five findings carry the whole project.

1. **The average rate is known very precisely, and that is nearly useless.** The Poisson MLE gives 2.982 departures per
   station-hour with a standard error of 0.0016. The counts, however, have a variance 31 times their mean. Every
   statement built on the Poisson model (interval, test, credible interval, forecast) covered 26% to 50% instead of 95%
   in our simulations, and more data did not help.
2. **What repairs inference is a model of the dependence, not more data.** Robust, quasi-likelihood and bootstrap
   intervals cover 90% to 95%. Units of one station are strongly dependent: cluster-robust errors are up to 28 times the
   naive ones, and one coefficient (station density) that looks overwhelmingly significant is not significant once the
   dependence is counted.
3. **Predicting beats explaining, but not on every criterion.** On days never seen in training, gradient boosting has a
   test deviance of 4.13 against 7.38 for the Poisson GLM (44% lower, significant by three different methods), yet it
   under-predicts the total of the test days by 11% whereas the GLM is within 1.6%. *Ranking well is not predicting the
   level well.*
4. **For the aggregate quantity that matters (total ride-minutes of a Wednesday), the model of the day-to-day
   variation matters far more than the model of the amounts.** All three frequency models give the same mean
   (1.866 million minutes), but the 99.5% quantile is 1.90 (Poisson), 1.93 (negative binomial) or **2.37 million**
   (with a common day factor), a gap of 25%. Accounting for the uncertainty of the parameters raises the independent-unit
   quantiles by 11% to 13%.
5. **A year of data would change the answers.** We have one month, one city, one year: no season, no trend, no weather,
   and a demand that is censored by empty stations.

**Recommendation.** To forecast departures by station and slot, use a tree ensemble trained with the Poisson deviance,
**recalibrate its total** against the last observed days, and report the interval of the *quantity of interest* with a
day-level random effect (a negative binomial with a common day factor), not an interval from the unit-level Poisson.
Size capacity for the 99.5% case of the day-factor model (about +27% above the mean, +47% if Wednesdays vary as much as
the five observed ones), not for the mean. Keep a GLM next to it for the rate ratios (evening peak $\times15.1$ the
night) and as a stable reference. Details and conditions are in Section 8.

## 2. Method: a reference world before every estimator

Each of the twelve steps follows one protocol so that a conclusion comes from evidence and not from code that looks
plausible. (1) The **reference world** (the simulation model with known parameters) is written first, together with
written expectations. (2) One seeded `numpy.random.default_rng` per experiment, one child per replication, and results
independent of the number of workers (tested). (3) **Monte Carlo standard errors** next to every estimate; a difference
counts only if it exceeds them. (4) **Theory** whenever a closed form exists (Cramer-Rao, mixture null law, sandwich
variance, closed-form moments of the total). (5) Unit tests of the closed forms, continuous integration. The two worlds
reused throughout are a *Poisson world* (the model is true) and an *overdispersed world* (negative binomial, matched to
the data); their contrast shows what each method does when its assumptions fail. Step 6 onwards uses *oracle* worlds:
a rich model fitted on all the data is taken as the truth and responses are simulated on the real covariates.

## 3. Data and model (Step 1)

The raw archive has 3,343,914 trips; the cleaning filters (durations of at most 24 hours; the operator already
removes trips under one minute) leave 3,336,901. Stations opened during the month are kept with the full exposure, which understates their
rate. 14.1% of the units are empty, the mean count is 14.3 and the variance 451. The rate changes by a factor of about
11 between night and evening peak and about 12 between central and peripheral stations. The working model
$Y_i\sim\mathcal P(\lambda e_i)$ is the reference every later result is judged against; sources, licence and
dictionary are in `docs/data_sheet.md`.

![Step 1: departures per day and per hour](../figures/step1_hourly_intensity.png)

## 4. From estimation to calibrated uncertainty (Steps 2 to 5)

**Estimation (Steps 2 and 3).** The Poisson MLE is $\sum Y_i/\sum e_i=2.982$; the negative binomial MLE gives
$\hat\lambda=3.256$, $\hat\alpha=1.940$ (the Poisson predicts $P(Y=0)\approx3\times10^{-5}$, the data show 14.1%, the
negative binomial 17.4%; AIC 1.69M against 6.32M). In the Monte Carlo ($R=5{,}000$) the Poisson MLE is unbiased and
efficient (variance ratio to the Cramer-Rao bound 0.97 to 1.03); the mean of the unit rates loses 7% as theory says; for
$\alpha$ the MLE beats the method of moments at every $n$ (MSE 0.158 against 0.424 at $n=50$) and the ratio grows with
$n$. No estimator is best on all of the parameter range: the Bayes estimator has 21% lower risk at the prior mean and
78% higher maximum risk.

**Tests and intervals (Step 4).** Poisson against negative binomial is rejected (LR statistic 4,626,544); the null law is
the boundary mixture $\tfrac12\delta_0+\tfrac12\chi^2_1$ (size 4.7%, 5.3%, 4.6%; the naive $\chi^2_1$ has size 2.2% to
2.9%). Wald, likelihood-ratio and Garwood intervals agree on the data ($[2.979,2.986]$) and differ only for small
counts; but **in the overdispersed world all three cover 26% at every sample size**, as $P(|Z|<1.96/\sqrt{31.5})=27\%$
predicts. The honest interval accounting for days is $[2.86,3.10]$, 37 times wider. Across 1,557 stations, no correction
gives a false-positive probability of 100%; Bonferroni controls it (0.058) with power 0.20, Benjamini-Hochberg controls
the FDR (0.047 to 0.052) with power 0.54; but a correction cannot repair an invalid test (a normal $z$-test with
estimated $\alpha$ still has Bonferroni FWER 0.209).

**Bayesian inference (Step 5).** With a gamma prior (expert: Gamma(1.12, 0.47); empirical Bayes: Gamma(0.90, 0.30)) the
posterior is Gamma$(a+T_j,b+E_j)$ and on the real data the prior is worth 0.3 to 0.5 hours against 720: the posterior
means move by 0.03% (median). Shrinkage does not improve point forecasts of the next week (MSE ratio 1.018 to 0.998).
The credible intervals cover **95.0% in the Poisson world and about 40% in the overdispersed one**; the Stein gain
(4.5% at 6 hours of data) vanishes with data and is *better on average, not for everybody* (the three lowest-rate
deciles lose).

![Step 5: coverage of credible intervals by decile](../figures/step5_coverage_by_decile.png)

**Lesson.** A wrong likelihood is repaired neither by a correction for multiplicity nor by a prior nor by more data.

## 5. Risk, complexity and regularization (Steps 6 to 8)

**Step 6: the MLE is an empirical risk minimiser.** The Poisson deviance equals $2(\ell_{\rm sat}-\ell)$; minimising it
numerically gives 2.982295901 against 2.982295904 in closed form. The loss defines the target (constant-model
minimisers: 2.979 under the deviance, 2.771 under squared error). On a 70/30 split the test deviance falls from 23.62
(constant) to 18.16 (slot), 9.77 (slot and centre), 7.25 (full GLM, 41 parameters), 6.58 (99 parameters) and 2.39
(boosting). The oracle decomposition (R = 300) separates *approximation* error (the full GLM stays 4.35 deviance units
above the oracle, four times the noise floor 1.05) from *estimation* error (0.376, 0.039, 0.0036 at $n=10^3,10^4,10^5$,
matching the first-order theory $\operatorname{tr}(A^{-1}B)/n$ within a ratio of 0.93 to 1.14). The rule of thumb $p/n$
underestimates the estimation error by 7 to 29 times when the class is wrong, and at 100,000 units estimation is under
0.3% of the excess risk: **the error is in the mean function, not in the sample.**

![Step 6: estimation error and its share](../figures/step6_estimation_share.png)

**Step 7: bias-variance.** One covariate (latitude), a known true log-rate, polynomials and splines of 1 to 12
parameters, $R=500$. The best complexity grows with $n$ (5 to 11 parameters from $n=200$ to 800, overdispersed); the
curves are not monotone because the best-in-class element is defined by a weighted loss; the sandwich variance matches
the simulation at $n=800$ and fails at the edges for $n=200$; the Poisson AIC over-fits under overdispersion (12.5
parameters against a best of 5, error 24 to 117 times the best) while the quasi-AIC does not.

**Step 8: regularization as inference.** Ridge and lasso are posterior modes (Gaussian prior, $\lambda=1/(n\tau^2)$;
Laplace prior, $\lambda=1/(nb)$; checked numerically). On the data, the penalty gains 0.03%. In the Monte Carlo (27
signals, 13 zeros, $R=300$) cross-validation and AIC keep 70% to 77% of the false positives, BIC 36%, the
one-standard-error rule 11% to 22%, and the exact support is almost never recovered. **The best selector is not the best
predictor**: the rule with fewest false positives has the largest error as fitted (its penalty shrinks the signals) and
the smallest after refitting.

![Step 8: selector against predictor](../figures/step8_selector_vs_predictor.png)

## 6. Inference and machine learning (Steps 9 and 10)

**Step 9: the full Poisson GLM.** Rate ratios against night, Monday: evening peak $\times15.1$, midday $\times8.9$,
morning peak $\times7.8$, holiday $\times1.13$; the weekend effect depends on the slot ($\times2.25$ at night,
$\times0.46$ in the morning peak). Diagnostics: Pearson dispersion 8.0, variance following $\mu+\alpha\mu^2$, residuals
of one station 67 times too dependent. Standard errors against the naive ones: quasi-Poisson $\times2.83$, robust
$\times2.19$, negative binomial $\times2.08$, cluster-robust by station $\times16.3$ (up to $\times28$). Station density,
with a likelihood-ratio statistic of 2,424, has a cluster-robust $\chi^2_6=3.2$, $p=0.78$. The coverage of nominal 95%
intervals (overdispersed oracle, $R=1{,}000$) is:

| method | $n=500$ | $n=2{,}000$ | $n=10{,}000$ |
|---|---|---|---|
| naive Poisson | 0.502 | 0.514 | 0.494 |
| quasi-Poisson | 0.926 | 0.931 | 0.930 |
| robust (HC1) | 0.927 | 0.947 | 0.947 |
| parametric bootstrap | 0.903 | 0.934 | 0.942 |

The coverage predicted from the standard-error ratio, $2\Phi(1.96\rho)-1$, matches within 0.01 in 23 of 24 settings.

![Step 9: coverage of nominal 95% intervals](../figures/step9_coverage.png)

**Step 10: GLM against machine learning** (train on days 1 to 21, test on days 22 to 30, Poisson deviance per unit):

| model | test deviance | Gini | calibration ($\sum\hat\mu/\sum y$) | random split |
|---|---|---|---|---|
| GLM (41 parameters) | 7.379 | 0.574 | 1.016 | 7.251 |
| ridge GLM (99) | 6.748 | 0.583 | 1.015 | 6.610 |
| nearest neighbours ($k=1$) | 5.381 | 0.599 | 0.925 | 8.129 |
| tree (4,096 leaves) | 4.334 | 0.614 | 0.990 | 3.286 |
| boosting (1,000 trees) | **4.133** | **0.619** | 0.889 | 2.390 |

A random split flatters the models that recognise a station (tree $-24\%$, boosting $-42\%$ against the temporal
split). The learning curves diagnose bias for the GLM (flat from 10,000 units) and variance for the three nonparametric
models (still falling at 163,485). In 50 repeated splits of 9 held-out days, GLM minus boosting is 4.25 (Nadeau-Bengio
se 0.22; the naive se is 4.7 times smaller), and a paired bootstrap *by station* gives $3.25\ [2.69,3.74]$; resampling
units instead of stations gives standard errors 3.0 to 4.4 times too small. Tree minus boosting is small and significant
(0.29, $p=0.025$). One of the 50 splits breaks the unpenalised GLM (deviance 91.6) because its only training Mondays are
the holiday: in a model with calendar categories, a split can make two effects indistinguishable.

![Step 10: Lorenz curves and calibration](../figures/step10_calibration_lorenz.png)

## 7. Mixtures, the total and the two kinds of uncertainty (Step 11)

**Amounts.** The 3,336,901 durations have mean 16.78 minutes and skewness 22.4, but are nearly normal on the log scale
(skewness 0.09). Our EM for $K$ log-normals increases the log-likelihood at every one of 4,498 iterations ($K=3$, from
$-1.65798$ to $-1.25697$ per trip) and agrees with `GaussianMixture` ($-1.2557099$ against $-1.2557098$); it beats
k-means by 0.047 to 0.075 per trip. BIC decreases up to $K=8$, the edge of our grid, so the true minimum is not found.
The mixture reproduces the mean (16.781 against 16.780) and the survival function up to 12 hours; a single log-normal
underestimates $P(X>12\text{ h})$ by a factor of about 900. A generalised Pareto fit above the 99th percentile gives a
shape of 0.82 (finite variance only because trips above 24 hours were cleaned).

**The total $S$ of the next Wednesday** (100,000 periods per model, every amount drawn, millions of minutes):

| frequency model | mean | sd | 99.5% quantile | expected shortfall | quantile / mean |
|---|---|---|---|---|---|
| Poisson | 1.8656 | 0.0121 | 1.8977 | 1.9015 | 1.017 |
| negative binomial | 1.8656 | 0.0265 | 1.9344 | 1.9431 | 1.037 |
| negative binomial + day factor | 1.8650 | 0.1841 | **2.3705** | **2.4438** | **1.271** |

The day factor has variance $\tau=0.0095$ (the ratio of observed to expected departures varies by 10% from day to day;
independent units would give 1.3%). The means agree to 0.03%; the quantile differs by 1.9% and 24.9%. With the day
factor the variability of the amounts is 0.3% of the variance of $S$; in the Poisson model it is 78.8%, which is why the
choice of the frequency model matters more than the choice of the amount distribution.

![Step 11: distribution of the total under three frequency models](../figures/step11_total_distribution.png)

**Aleatoric against epistemic.** Bootstrapping the days (200 replications of the GLM, the dispersion, the Wednesday
profile and the mixture) separates what remains random when the parameters are known (*aleatoric*: day, units,
amounts) from what is due to not knowing them (*epistemic*, mostly the level of a Wednesday, resting on five days):

| | Poisson | negative binomial | + day factor |
|---|---|---|---|
| 99.5% quantile, plug-in | 1.8971 | 1.9344 | 2.3699 |
| with parameter uncertainty | 2.1383 | 2.1569 | 2.4015 |
| increase | +12.7% | +11.5% | +1.3% |
| epistemic share of $\operatorname{Var}(S)$ | 99.0% | 95.5% | 37.5% |

For the independent-unit models almost all the variance of $S$ comes from ignorance of the parameters, not from chance;
an interval that ignores it is too narrow by 11% to 13% at the quantile. Aleatoric uncertainty does not shrink with more
data about the same month (it is the weather and events common to all stations); epistemic uncertainty does (more days
shrink the error on the level of a Wednesday). Two of the five observed Wednesdays remain in the lower tail of the
day-factor model (percentiles 0.02 and 0.04), because the pooled $\tau$ is smaller than what Wednesdays alone show
(0.027; the quantile would then be 2.74, +15.7%).

![Step 11: parameter uncertainty](../figures/step11_parameter_uncertainty.png)

## 8. Synthesis (Step 12)

### 8.1 Deviance, likelihood and cross-entropy are one object

For one unit, the Poisson deviance is $d(y,\mu)=2\{y\log(y/\mu)-(y-\mu)\}=2\{\ell(y;y)-\ell(y;\mu)\}$, twice the gap
between the saturated log-likelihood and the model log-likelihood. Three consequences.

- **Minimising the deviance is maximum likelihood** (Step 6: 2.982295901 against 2.982295904). It is the same
  estimator seen as empirical risk minimisation.
- **Its expectation is a Kullback-Leibler divergence.** If the truth is $\mathcal P(\mu^\*)$,
  $\tfrac12 d(\mu^\*,\mu)=\mu^\*\log(\mu^\*/\mu)-\mu^\*+\mu=\mathrm{KL}\{\mathcal P(\mu^\*)\,\|\,\mathcal P(\mu)\}$.
  The excess risk we decomposed in Step 6, $d(\mu^\*,\hat\mu)$, is exactly twice a KL divergence, which is why its
  approximation and estimation parts add (a Pythagorean identity for the exponential family).
- **It is the cross-entropy of deep learning, up to a term that does not depend on the model.** The negative
  log-likelihood of a Poisson count is $\mu-y\log\mu+\log y!$, a cross-entropy between the empirical distribution and the
  model plus the entropy of the data. For a classifier with softmax outputs the loss is the negative log-likelihood of a
  categorical variable, and conditionally on the total, independent Poisson counts are multinomial: the departures of a
  slot spread over stations is a classification problem whose cross-entropy loss equals our deviance up to a constant.
  Our boosting model is trained with this loss; a neural network with a Poisson head would be trained with the same one.
  The consequence is practical: *the loss is a statement about the noise*. The constant model's minimiser is 2.979 under the
  deviance, 2.771 under squared error and an unrelated 0.407 under the log-loss of "at least one departure", and each
  wins on its own loss only (test deviance 56.0 against 23.6). Squared error treats a unit of 1,000 and a unit of 3
  departures as equally noisy; the deviance does not (the top 1% of units carry 29% to 33% of the squared error and only
  12% to 14% of the deviance).

### 8.2 Aleatoric and epistemic uncertainty, as we measured them

Aleatoric uncertainty is the randomness that remains when the model and its parameters are known; epistemic
uncertainty is what comes from not knowing them. In our work both are measured, not asserted.

- *Aleatoric*: the noise floor of the oracle (1.05 deviance units per unit, Step 6); the variance $\mu+\alpha\mu^2$ of a
  unit (Step 9); the day factor and the amounts in the total (Step 11: 62.5% of $\operatorname{Var}(S)$ with the day factor).
- *Epistemic*: the estimation error that falls as $1/n$ (Step 6), the width of intervals that shrinks with the number of
  days (Steps 4 and 9), the parameter variance of the total (Step 11: 37.5%, 95.5% or 99.0% depending on the model).
- **The split depends on the model.** The same data give an epistemic share of 99% under the Poisson model and 37.5%
  under the day-factor model: the variance the Poisson model calls "ignorance of the level" is, in the richer model,
  "the weather of that day". Calling something epistemic only means that more data of the same kind would remove it.
- **Epistemic uncertainty also hides in the model itself**, which no parameter bootstrap sees: the Poisson, quasi-Poisson,
  negative binomial and cluster-robust intervals differ by up to 28 times, and the first covers 26% to 50%.

### 8.3 Calibration: ranking is not level

The Gini index of boosting is the best (0.619) and the spread of Gini across models is small (0.574 to 0.619) while
the deviance varies by 44%: the models rank units about equally well and differ mostly in the *level* they predict.
Boosting under-predicts the total of the test days by 11% (calibration 0.889, between 0.85 and 0.93 in each decile),
nearest neighbours by 7.5%, while the GLM and the tree are within 1.6%. Other calibration failures are visible earlier:
the Poisson event probability is too high for empty units (predicted share of zeros 0.070 against 0.141 observed,
Step 6); the credible intervals of Step 5 cover 40% instead of 95%; the posterior predictive covers 57% to 71% of the
observed weeks. A decision that uses a *level* (bikes to deploy, minutes to staff) needs calibration; a decision that
uses a *ranking* (which stations to inspect first) needs a good Gini. We did not test the cause of boosting's drift
(the day of the month is never seen above day 21), which is a hypothesis.

### 8.4 What the data cannot tell us

- **Collection and selection.** Only departures that happened are recorded: an empty station records none, so demand is
  **censored** and the observed rate is a lower bound of the need. Trips under one minute and over 24 hours were removed
  by the operator or by us. Stations opened in June get the full exposure and look less used than they are.
- **Dependence.** Units of one station share its position, its neighbourhood and its capacity; units of one day share the
  weather and the events. We treated these as independent in the oracle worlds (a limit), and measured their cost on the
  real data (cluster-robust errors up to $\times28$; day-factor variance 0.0095, about 56 times the independent value).
- **Non-stationarity.** One month, one year: no season, no trend, no year-over-year growth, a holiday (20 June) as the
  only special day, and the weather is not a covariate. The five Wednesdays that fix the level of the next Wednesday
  carry an uncertainty of 6.3%, and any model trained on June extrapolates blindly to January.
- **Oracle worlds are fitted models.** What is "true" in Steps 6 to 9 depends on the estimator that built it (boosting, a
  22-parameter spline, the full GLM); the simulated worlds have fewer zeros (9.5% to 10.1% against 14.1%) and one
  dispersion for every unit. A result about coverage in an oracle world says the method *can* work, not that it works on
  the data.
- **Evaluation is one split deep.** The only temporal test is nine days of June; the hyper-parameters were tuned once
  (days 16 to 21) and the nearest-neighbour model chose the smallest possible $k$.

### 8.5 Recommendation

For the operator who must decide where to place bikes and how much capacity to plan.

1. **Model of the rate.** Use a tree ensemble trained with the Poisson deviance for station-by-slot forecasts (44%
   lower test deviance than the GLM, significant by the repeated splits and by the bootstrap by station). Keep the GLM as
   a reference and for interpretation: its rate ratios (evening peak $\times15.1$ the night, weekend effects that depend on
   the slot) are what a planner can read, and its level is stable.
2. **Calibrate the level.** Before using the total, rescale the forecast so that its sum matches the last observed days
   (boosting under-predicted by 11%). Check the calibration by decile of predicted rate, not only the ranking.
3. **Quote uncertainty on the quantity of interest.** Use a negative binomial with a common day factor, bootstrap the days
   for the parameters, and report the 99.5% quantile with parameter uncertainty: for a Wednesday, about **2.4 million
   ride-minutes (+27% over the mean of 1.87 million)**, and 2.7 million (+47%) if the day-to-day variation of Wednesdays
   is as large as the five observed ones. A Poisson forecast (1.90 million, +1.7%) would leave four of the five observed
   Wednesdays outside its simulated range.
4. **Do not read per-station tests literally.** With dependence by station, use cluster-robust inference or the
   bootstrap by station; with 1,557 tests, use Benjamini-Hochberg.
5. **Collect what the data cannot give**: at least one year, the weather, the number of bikes available at each station
   (to model censoring), and the operator's events. These would reduce the epistemic uncertainty that dominates the
   variance of the total in the independent-unit models, and would turn the day factor from a nuisance into a covariate.

## 9. Limits and honesty

- The step-by-step limits are in the notes `docs/milestone1_note.md` and `docs/milestone2_note.md` and in the last cell
  of every notebook; the main ones are repeated in Section 8.4.
- **Step 11.** The BIC minimum is at the edge of the grid ($K=8$); the bootstrap by day lowers $\tau$ (mean 0.0069
  against 0.0095, so the epistemic uncertainty of the day-factor model is, if anything, understated); the day factor is
  gamma, one variance for all weekdays (Wednesdays vary more than Fridays), independent between periods and of the
  stations; amounts are independent of slot, station and rider type; the totals of the 200 bootstrap replications use a
  normal approximation (validated to 0.13% on the quantile); on `step11_mixture_fit.png` the EM curve of the BIC leaves
  the log scale at $K=8$ (not re-rendered).
- **Step 10.** Hyper-parameters tuned once, kept for the learning curves and the repeated splits; repeated cross-validation
  holds out random days, so it measures interpolation between days, not forecasting.
- **Step 9.** `statsmodels` could not be used on all 233,550 units (memory) and was replaced by our own IRLS, validated on
  a subsample. `nbconvert` made the Linux subsystem of the development machine crash for notebooks 09 to 11, whose
  executed outputs come from a script running the same cells in one process.
- **Not done.** The optional hierarchical model in PyMC (bonus of Step 5), and the oral defense, which the two authors give.
- **Reading.** Monte Carlo errors are reported; where a reported gap is within them, we say so.

## 10. Reproducibility

```bash
make install && make data && make test && make notebooks
```

Raw data are downloaded by `scripts/download_data.py` and never committed. Seeds: 3001 to 3003, 4000 to 4004, 5001 and
5002, 6000 to 6002 and 6099, 7001, 7002 and 7099, 8000 to 8003, 9000 to 9002, 10001 to 10003, 11001 to 11004. Simulation
times on the development machine (5 workers): 223 s to 1,649 s per step, step 11 about 15 minutes. Modules: `data`, `risk`,
`biasvar`, `regularization`, `glm`, `compare`, `mixture`, with 117 unit tests.

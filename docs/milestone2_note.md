# Milestone 2 note: from a model to a decision, risk and inference (Steps 6 to 9)

Jessem Mokhtari, Yacine Hachicha. Citi Bike (New York), June 2022.
Every number below is produced by the notebooks `06` to `09` in `notebooks/` (fixed seeds, reported in each notebook).

## 1. Where Milestone 1 left us

Milestone 1 established that the Poisson model $Y_i\sim\mathcal P(\lambda e_i)$ is a poor description of the 233,550
station-slot-day units (variance-to-mean ratio 31, Pearson dispersion 35) and that the rate depends strongly on the
time slot and on the station. Steps 6 to 9 ask what a **richer model** buys, how much of the remaining error is
**approximation** (the model is too simple) or **estimation** (the sample is too small), how to **choose the
complexity**, and how far the **inference** of the full GLM can be trusted.

The method is the same as before: a written **reference world** first, one seeded generator per experiment, Monte Carlo
standard errors reported, comparison with theory where a closed form exists, and unit tests of the closed forms
(94 tests, continuous integration). Steps 6 to 9 reuse two worlds: an **oracle** (a rich model fitted on all data is taken
as the truth, responses are simulated on the real covariates) with either Poisson or overdispersed noise.

## 2. Step 6: empirical risk and the oracle

**The MLE is an empirical risk minimiser.** The Poisson deviance equals $2(\ell_{\rm sat}-\ell)$, so minimising it is
maximising the likelihood; numerically the minimiser of the deviance of the constant model is 2.982295901 against the
closed-form MLE 2.982295904. The loss defines the target: for the constant model the minimiser is 2.979 under the
deviance, 2.771 under the squared error and 0.407 under the log-loss of "at least one departure" (a different quantity).
Each wins on its own loss, and the log-loss one is far off on the others (test deviance 56.0 against 23.6).

**Train and test** (random 70/30 split, 163,485 / 70,065 units). Test deviance of the constant model 23.62; with one
rate per time slot 18.16 ($-23\%$); slot and distance to the centre 9.77 ($-59\%$); the full GLM (41 parameters) 7.25
($-69\%$); a 99-parameter GLM 6.58 ($-72\%$); gradient boosting with Poisson loss 2.39 ($-90\%$). The three losses rank
the models identically but weigh units differently: the top 1% of units carry 29% to 33% of the squared error and only
12% to 14% of the deviance. The Poisson event probability is too high for empty units (predicted share of zeros
0.070 for the GLM and 0.094 for boosting, observed 0.141). On a **temporal split** (days 1 to 21 against 22 to 30) the
GLMs move by 0% to 2% but boosting goes from 2.39 to 4.13: part of its advantage is seeing the same station on
neighbouring days. It still beats the best GLM (7.38).

**Oracle decomposition** (boosting on all data as the truth, 300 replications per size and world, $n=1{,}000$,
10,000, 100,000). The excess deviance risk has a closed form for any noise law, and splits exactly:

| Class | parameters | approximation error | estimation share of the excess risk at $n=1{,}000$ |
|---|---|---|---|
| constant | 1 | 20.69 | 0.14% |
| slot | 5 | 15.23 | |
| slot + centre | 11 | 6.89 | |
| full GLM | 41 | 4.35 | 8.0% (estimation error 0.376) |
| rich GLM | 99 | 3.68 | 15.9% (estimation error 0.693) |

The estimation error falls as $1/n$ (full GLM 0.376, 0.039, 0.0036) and matches the first-order theory
$\operatorname{tr}(A^{-1}B)/n$ within a ratio of 0.93 to 1.14 in all 30 settings. The rule of thumb $p/n$ is far too
optimistic when the class is wrong: the true estimation error is 7 to 29 times $p/n$. At $n=100{,}000$ estimation is
at most 0.3% of the excess risk: **more data would not help these GLMs; the error is in the mean function** (the full GLM
stays 4.3 deviance units above the oracle, four times the noise floor of 1.05).

## 3. Step 7: the bias-variance trade-off

One covariate (latitude of the station), a known true log-rate (a 22-parameter spline fitted to the real marginal
profile), polynomials of degree 1 to 12 and cubic splines with 2 to 11 knots, $R=500$, $n=200$ and 800, Poisson and
overdispersed noise. Bias is exact (best element of the class), the variance is checked against the sandwich formula.

- A straight line is almost pure bias: integrated squared error of the log-rate 0.80 against 0.04 to 0.05 for the best
  choice at $n=800$.
- **The best complexity grows with $n$**: overdispersed world, $p^\star=5$ at $n=200$ and 11 at $n=800$ for both families
  (minimal error 0.110 and 0.050 for polynomials, 0.106 and 0.035 for splines). Overdispersion lowers it.
- The curves are **not monotone**: the best element of a class is defined by the (rate-weighted) deviance, the error is
  averaged without weights; the squared bias of polynomials rises from 0.044 ($p=7$) to 0.075 ($p=9$).
- The sandwich variance matches the Monte Carlo variance at $n=800$ (ratio 1.01 to 1.40) and **fails at the edges at
  $n=200$** (ratio up to 23 for polynomials, 125 for splines): about 4 units of the sample lie in the southern tail.
- Overdispersion multiplies the variance by 4.8 to 5.8, not by $1+\alpha\bar\mu\approx27$: the factor is $1+\alpha\times$
  the local count (36 at the centre, 3.6 at the edge) and the integrated variance is dominated by the low-count edges.
- **Choosing $p$ from the sample.** At $n=200$ with overdispersed noise the Poisson AIC picks 12.5 parameters on average
  (best fixed: 5) and its error is 24 times (polynomials) and 117 times (splines) the best; the quasi-AIC picks 5.5 and
  6.6 parameters (error 8 and 2.3 times the best). At $n=800$ the selection costs at most 17%.

## 4. Step 8: regularization as inference

**Ridge and lasso are posterior modes**: Gaussian prior $\mathcal N(0,\tau^2)$ gives ridge with $\lambda=1/(n\tau^2)$,
Laplace prior of scale $b$ gives the lasso with $\lambda=1/(nb)$ (derivation in the notebook, checked numerically: the
posterior mode found by BFGS and the ridge solver agree to $4\times10^{-4}$, the lasso solution satisfies the optimality
conditions to $2.5\times10^{-9}$). Our proximal-Newton solver agrees with `PoissonRegressor` to $9\times10^{-5}$;
`statsmodels.fit_regularized` does not reach the optimum on this problem (higher objective, optimality violation 0.47
to 0.49) and is used only as a cross-check.

**On the data** (5,000 training units, 41 coefficients) the penalty hardly matters: the test deviance is 7.3433 for the
lasso chosen by CV, 7.3436 for the ridge and 7.3453 for the unpenalised GLM (a gain of 0.03%); the one-standard-error rule
keeps 29 coefficients and costs 1.6%.

**Monte Carlo** (sparse GLM oracle: 27 signals, 13 zeros, orthonormal contrasts, $R=300$, $n=2{,}000$ and 20,000):

| Poisson world, $n=2{,}000$ / 20,000 | false-positive rate | prediction error / true-support GLM (as fitted) | with refit |
|---|---|---|---|
| CV | 0.71 / 0.77 | 1.36 / 1.39 | 1.45 / 1.45 |
| AIC | 0.70 / 0.74 | 1.36 / 1.41 | 1.45 / 1.45 |
| BIC | 0.36 / 0.36 | 1.85 / 1.94 | 1.39 / 1.35 |
| CV, one-standard-error rule | 0.22 / 0.11 | 2.95 / 6.46 | 1.39 / 1.22 |

The exact support is almost never recovered (0 for CV and AIC; 10.3% $\pm$ 1.8% for the one-standard-error rule at
$n=20{,}000$) and BIC's false-positive rate does not fall with $n$. Under overdispersion the Poisson AIC and BIC keep
almost everything (0.95 and 0.86), cross-validation much less (0.50 and 0.66). **Why the best selector is not the best
predictor:** the rule with the fewest false positives has the largest error as fitted, because its large penalty shrinks
the signals too; refitting the unpenalised GLM on its support removes the shrinkage. The ridge equals the unpenalised GLM;
what helps at small $n$ is the lasso, because a third of the truth is exactly zero.

## 5. Step 9: the full Poisson GLM and its inference

**Rate ratios** (reference: night, Monday): evening peak $\times15.1$, midday $\times8.9$, morning peak $\times7.8$,
Friday $\times1.21$, holiday $\times1.13$; the weekend effect depends on the slot ($\times2.25$ at night, $\times0.46$ in
the morning peak). The day of month has no clear effect (cluster-robust interval $[0.994, 1.021]$). The three
geographic blocks cannot be read one by one (the distance to the centre is a function of latitude and longitude);
their joint effect ranges from $\times0.14$ to $\times4.29$ against the median station (1% and 99% of stations).

**Diagnostics.** Pearson dispersion 8.0, deviance per degree of freedom 7.3, 33.5% of Pearson residuals beyond 2 in
absolute value. The variance follows $\mu+\alpha\mu^2$ (top decile: empirical variance 1,090, Poisson 50, $\alpha=0.40$
gives 1,071). Calibration by decile is within 8% except the lowest decile (observed 1.05, predicted 0.77). Units of one
station are strongly dependent: the variance of the station means of the residuals is 67 times the independent value.

**Four repairs**, standard errors against the naive ones (median over the 41 coefficients): quasi-Poisson $\times2.83$,
robust (HC1) $\times2.19$, negative-binomial GLM $\times2.08$ ($\hat\alpha=0.579$, AIC 1.44 million against 2.50
million), cluster-robust by station $\times16.3$ (up to $\times28$). Block tests: naive Wald and likelihood-ratio
statistics are far too large; under cluster-robust inference all blocks stay significant except the **station density
($\chi^2_6=3.2$, $p=0.78$, against a likelihood-ratio statistic of 2,424)**.

**Monte Carlo #5: actual coverage of nominal 95% intervals** (overdispersed oracle, 40 coefficients, $R=1{,}000$;
bootstrap on 200 replications; Monte Carlo error 0.007 and 0.015):

| method | $n=500$ | $n=2{,}000$ | $n=10{,}000$ |
|---|---|---|---|
| naive Poisson | 0.502 | 0.514 | 0.494 |
| quasi-Poisson | 0.926 | 0.931 | 0.930 |
| robust (HC1) | 0.927 | 0.947 | 0.947 |
| parametric bootstrap (negative binomial) | 0.903 | 0.934 | 0.942 |

In the Poisson world all methods are within 0.92 and 0.95. The naive intervals cover about 50% because their standard
errors are 0.35 times the true ones, and the coverage predicted from this ratio, $2\Phi(1.96\rho)-1$, matches the
measured one within 0.01 in 23 of 24 settings. Quasi-Poisson is right on average but not coefficient by coefficient
(0.78 to 0.99). The robust interval is below nominal at $n/p=12$ and the bootstrap is not better than it.

## 6. What the four steps say together

1. **The error is in the mean function, not in the sample.** At 100,000 units estimation is under 0.3% of the excess
   risk of the GLMs, and the GLM stays four times the noise floor above the oracle. A model that uses the position of the
   station (boosting) gains 90% of the deviance, but its deviance rises by 73% between a random and a temporal split
   (2.39 to 4.13): its gain must be judged on a split that separates days.
2. **Choosing the complexity is a trade-off whose optimum depends on $n$ and on the noise.** The best polynomial or
   spline size goes from 5 to 11 parameters when $n$ goes from 200 to 800, and the Poisson AIC and BIC over-fit as soon as
   the counts are overdispersed; cross-validation and the quasi-AIC do not.
3. **Regularization simplifies, it does not predict better here.** On the data it gains 0.03%; in simulation the lasso
   keeps three quarters of the true zeros when the penalty is chosen for prediction, and the selector that cleans the
   support predicts worst as fitted.
4. **Naive inference is not usable on these counts.** The Poisson standard errors are 2 to 28 times too small,
   because of overdispersion (repaired in simulation by the robust interval, 0.947 coverage) and because of dependence
   inside stations, which only a cluster-robust analysis addresses (station density is not significant once it is).

**Consequence for the next steps.** Step 10 compares the GLM with machine-learning models using the deviance on a split
by day, and Step 11 simulates the aggregate quantity with parameter uncertainty; both must carry the station-level
dependence and the overdispersion measured here.

## 7. Limits and honesty

- The oracles are **fitted models**: what is "true" depends on the estimator that produced it (boosting in Step 6, a
  22-parameter spline in Step 7, the full GLM in Steps 8 and 9). The simulated worlds have too few zeros (9.5% to 10.1%
  against 14.1%) and a single dispersion for all units.
- Units are drawn **with replacement and independently**: the dependence inside stations that dominates the real data is
  not in the oracle. The coverage of Step 9 shows that robust intervals handle overdispersion, not that they cover on the
  data.
- The boosting hyper-parameters were tuned on the test split (slightly optimistic); a tiny ridge keeps the largest GLM
  finite where a cell has only zero counts.
- Step 7 uses one truth shape; the first-order variance fails at the edges for $n=200$, and the best $p$ of neighbouring
  sizes is often within the error bars. Step 8 uses orthonormalised contrasts (a first test on the correlated columns
  recovered almost nothing), one random choice of zeros, smallest true coefficients below one standard error, and
  $R=300$ as the step asks (the general minimum is 1,000).
- Step 9: the bootstrap has 200 replications; `statsmodels` could not be used on all units (memory) and was replaced by
  our own IRLS, checked against it on a subsample. On the development machine, `nbconvert` made the Linux subsystem
  crash for notebook 09, whose executed outputs were produced by a script running the same cells in one process.

## 8. Reproducibility

```bash
make install && make data && make test && make notebooks
```

Notebooks run in order `06` to `09` after `01` to `05` (simulation times: 577 s, 32 s, 496 s plus 1,649 s, and 266 s).
Seeds: 6000 to 6002 and 6099; 7001, 7002 and 7099; 8000 to 8003; 9000 to 9002. Raw data are downloaded by
`scripts/download_data.py` and never committed. Modules: `risk.py`, `biasvar.py`, `regularization.py`, `glm.py`, each with
unit tests (94 in total).

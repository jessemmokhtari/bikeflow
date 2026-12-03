# Oral defense preparation

Likely questions, with the short answer and the number that backs it (all from the notebooks; see `docs/final_report.md`).

## Method
- **Why simulate before estimating?** The reference world has known parameters, so bias, coverage and power can be
  measured, and expectations written first cannot be bent to the result. Each notebook ends with the expectations that
  were confirmed or refuted (several were refuted: Step 10 nearest neighbours, Step 11 parameter uncertainty).
- **How many replications and why?** 5,000 for estimators (Step 3), 1,000 for coverage, 300 where a step asks for it
  (Steps 6 and 8). The Monte Carlo error is printed beside each estimate (0.007 for a coverage near 0.95 at $R=1{,}000$).

## Poisson, overdispersion, dependence
- **Why is Poisson wrong?** Variance-to-mean 31, Pearson dispersion 35 (8.0 after covariates), $P(Y=0)$ predicted $3\times10^{-5}$ against 14.1% observed.
- **Why do intervals cover 26%?** Standard errors are $1/\sqrt{31.5}$ of the true ones: $2\Phi(1.96/\sqrt{31.5})-1=27\%$.
- **What fixes it?** Quasi-Poisson 0.93, HC1 0.947, bootstrap 0.94 (Step 9). For station dependence only cluster-robust (up to $\times28$).
- **Station density significant?** Likelihood ratio 2,424, cluster-robust $p=0.78$: not significant.

## Risk and complexity
- **Deviance and likelihood?** $D=2(\ell_{\rm sat}-\ell)$; minimiser 2.982295901 against closed form 2.982295904.
- **Deviance and cross-entropy?** Same object up to a term free of the model; $\tfrac12 d(\mu^\*,\mu)$ is a KL divergence.
- **Approximation or estimation error?** Approximation: the full GLM is 4.35 above the oracle, noise floor 1.05; estimation 0.376, 0.039, 0.0036 at $n=10^3,10^4,10^5$.
- **Why not $p/n$?** 7 to 29 times too small when the class is wrong.
- **AIC or CV?** Poisson AIC over-fits under overdispersion (12.5 parameters against 5); CV and quasi-AIC do not.
- **Why is the best selector not the best predictor?** Its penalty shrinks the signals; after refit the ordering reverses.

## Machine learning and calibration
- **Is boosting better than the GLM?** 4.13 against 7.38 (44%), bootstrap by station $[2.69, 3.74]$ for the difference; but 11% under-prediction of the total.
- **Why a bootstrap by station?** Resampling units gives standard errors 3.0 to 4.4 times too small.
- **Why does a random split mislead?** It lets tree and boosting recognise the station on neighbouring days (boosting 2.39 against 4.13).
- **Gini against calibration?** Gini 0.574 to 0.619 varies little; the level varies by 11%.
- **What went wrong in split 23?** Only training Mondays are the holiday; the GLM's holiday and Monday effects are confounded (deviance 91.6).

## Mixtures and the total
- **EM correct?** Log-likelihood never decreases in 4,498 iterations; matches `GaussianMixture` to $10^{-7}$ per trip.
- **Why $K=8$?** It is the edge of the grid, not a proven optimum.
- **Why do three models give the same mean?** Linearity: $E[S]=E[N]\,E[X]$ whatever the law of $N$.
- **Why does the quantile move?** $\operatorname{Var}(N)$ and the day factor; the 99.5% quantile is 1.90, 1.93, 2.37 million.
- **Aleatoric against epistemic?** Share of $\operatorname{Var}(S)$ due to parameters: 99.0%, 95.5%, 37.5%; it depends on the model.
- **Weak point of the day factor?** One $\tau$ pooled over weekdays (0.0095 against 0.027 for Wednesdays alone); two observed Wednesdays in the lower tail.

## Honest limits to volunteer
One month and one year, no weather, censored demand, oracle worlds are fitted models, dependence missing from the
simulated worlds, nbconvert replaced by a script on the development machine, PyMC bonus not done.

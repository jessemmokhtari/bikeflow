# BikeFlow — Predicting Bike-Sharing Demand and Ride Duration

[![CI](https://github.com/jessemmokhtari/bikeflow/actions/workflows/ci.yml/badge.svg)](https://github.com/jessemmokhtari/bikeflow/actions/workflows/ci.yml)

Inference and Monte Carlo on real count data: Citi Bike (New York), June 2022.

The project models the number of bike departures per station and time slot with every method of the course
(Poisson and negative binomial inference, Bayesian shrinkage, Poisson GLM, regularization, machine learning),
then uses Monte Carlo simulation to quantify the uncertainty of each conclusion.

## Installation

```bash
python -m venv .venv && source .venv/bin/activate    # Windows: .venv\Scripts\activate
make install     # editable install of the package and its dependencies (pyproject.toml)
make data        # downloads the official archive into data/raw/ (not versioned)
make test        # unit tests
make notebooks   # executes every notebook in order
```

`make help` lists all commands. Without `make` (plain Windows), run the equivalent commands from the `Makefile`,
for example `pip install -r requirements.txt` then `python -m pytest`.

## Repository structure

| Path | Content |
|---|---|
| `src/bikeflow/data.py` | loading, quality checks, cleaning, station × day × slot aggregation, exposure |
| `src/bikeflow/estimation.py` | Poisson and negative binomial estimators (MLE, method of moments) |
| `src/bikeflow/bayes.py` | Gamma-Poisson posterior, empirical Bayes, posterior predictive |
| `src/bikeflow/inference.py` | equidispersion test, Wald / likelihood-ratio / Garwood intervals, Bonferroni and Benjamini-Hochberg |
| `src/bikeflow/risk.py` | Poisson deviance and other losses, GLM fitting by IRLS, oracle excess-risk decomposition |
| `src/bikeflow/mixture.py` | EM for mixtures of log-normals, frequency models of a period, total quantity simulation, bootstrap of the parameters |
| `src/bikeflow/compare.py` | model comparison under the Poisson deviance: tree, boosting, k nearest, Lorenz and Gini, paired bootstrap, repeated cross-validation by day |
| `src/bikeflow/glm.py` | Wald covariances (naive, quasi, robust, cluster), negative-binomial GLM, parametric bootstrap, coverage simulation |
| `src/bikeflow/regularization.py` | penalised Poisson regression (ridge, lasso) by proximal Newton, CV/AIC/BIC choice of the penalty, sparse oracle simulation |
| `src/bikeflow/biasvar.py` | polynomial and spline bases, bias-variance Monte Carlo of the log-rate, sandwich variance, AIC selection |
| `src/bikeflow/montecarlo.py` | vectorised Monte Carlo simulations and summaries with Monte Carlo errors |
| `notebooks/01_step1_model.ipynb` | step 1: data quality, descriptive statistics, model assumptions, sufficiency |
| `notebooks/02_step2_estimation.ipynb` | step 2: MLE, method of moments, negative binomial |
| `notebooks/03_step3_estimator_properties.ipynb` | step 3, Monte Carlo #1: bias, variance, Cramér-Rao bound, normality, decision theory |
| `notebooks/04_step4_tests_intervals.ipynb` | step 4, Monte Carlo #2: boundary likelihood-ratio test, interval coverage, Bonferroni and Benjamini-Hochberg |
| `notebooks/05_step5_bayesian.ipynb` | step 5, Monte Carlo: Gamma-Poisson per station, expert and empirical Bayes priors, calibration, Stein effect, prediction |
| `notebooks/06_step6_empirical_risk.ipynb` | step 6, Monte Carlo (oracle): MLE as empirical risk minimiser, three losses, approximation against estimation error |
| `notebooks/07_step7_bias_variance.ipynb` | step 7, Monte Carlo #3: squared bias and variance of the estimated log-rate against model complexity (polynomials, splines), profiles, AIC and quasi-AIC |
| `notebooks/08_step8_regularization.ipynb` | step 8, Monte Carlo #4: ridge and lasso as posterior modes, penalty chosen by CV, AIC and BIC, support recovery on a sparse GLM oracle |
| `notebooks/09_step9_poisson_glm.ipynb` | step 9, Monte Carlo #5: full Poisson GLM, rate ratios, block tests, diagnostics, quasi-Poisson / robust / cluster / negative-binomial repairs, coverage of Wald intervals under overdispersion |
| `notebooks/10_step10_models_vs_ml.ipynb` | step 10, Monte Carlo #6: GLM, ridge GLM, tree, boosting and k nearest neighbours under the Poisson deviance, calibration, Lorenz and Gini, learning curves, repeated cross-validation and paired bootstrap |
| `notebooks/11_step11_mixtures_total.ipynb` | step 11, Monte Carlo #7: trip durations as amounts, EM for log-normal mixtures (against GaussianMixture and k-means, BIC), generalised Pareto tail, total quantity of a day under three frequency models, parameter uncertainty |
| `docs/data_sheet.md` | data sheet: source, licence, sizes, data dictionary, quality issues |
| `docs/milestone1_note.md` | milestone 1 note (steps 1 to 5): method, results, limits |
| `docs/milestone2_note.md` | milestone 2 note (steps 6 to 9): risk, bias-variance, regularization, GLM inference |
| `docs/final_report.md` | final report (steps 1 to 12): synthesis, uncertainty, calibration, recommendation |
| `docs/defense_prep.md` | oral defense preparation: likely questions and answers with the numbers |
| `figures/` | figures produced by the notebooks |
| `tests/` | unit tests |
| `scripts/download_data.py` | downloads the raw data |
| `pyproject.toml`, `requirements.txt` | package metadata and dependencies |
| `Makefile` | shortcuts: install, data, test, notebooks, clean |

## Data and column roles

Source: <https://s3.amazonaws.com/tripdata/2022-citibike-tripdata.zip> (member `202206-citibike-tripdata.zip`),
published under the Citi Bike Data License Agreement. June 2022: 4 CSV files, 3,343,914 raw trips.

| Role | Variable |
|---|---|
| Y_i (count) | departures per (station, day, slot) |
| e_i (exposure) | slot length in hours (3 to 6) |
| groups | start station (1,557) |
| covariates | slot, day of week, weekend, holiday; distance to centre, station density, latitude, longitude, day of month |
| amounts | trip duration (minutes), linked to its unit through `unit_id` |

After cleaning: 233,550 units (1,557 stations × 30 days × 5 slots), 14.1% zeros, mean 14.3, variance 451.

## Authors and licence

Jessem Mokhtari, Yacine Hachicha.

The code is released under the MIT licence (see `LICENSE`). It does not cover the Citi Bike data, which remain
under the Citi Bike Data License Agreement and are not redistributed here.

## Reproducibility

Every simulation uses one `numpy.random.default_rng(seed)` per experiment, with the seed reported in the notebook.
Raw data is never committed: only the download script is.

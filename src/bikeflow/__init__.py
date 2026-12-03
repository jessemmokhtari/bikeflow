"""BikeFlow: inference and Monte Carlo on Citi Bike departure counts.

Modules
-------
data        loading, cleaning and station x day x slot aggregation
estimation  Poisson and negative binomial point estimators
bayes       Gamma-Poisson posterior, empirical Bayes and posterior predictive
inference   hypothesis tests, confidence intervals and multiple-testing corrections
risk        losses, Poisson GLM by IRLS, oracle excess-risk decomposition
biasvar     polynomial and spline bases, bias-variance Monte Carlo of the log-rate
regularization  ridge and lasso Poisson regression, penalty selection, sparse-oracle Monte Carlo
glm         Wald covariances, negative-binomial GLM, bootstrap, coverage Monte Carlo
compare     classical models against machine learning under the Poisson deviance
mixture     EM for log-normal mixtures, total quantity of a period
montecarlo  vectorised Monte Carlo simulations with Monte Carlo errors
"""

__version__ = "0.1.0"

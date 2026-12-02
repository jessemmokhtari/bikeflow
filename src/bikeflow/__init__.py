"""BikeFlow: inference and Monte Carlo on Citi Bike departure counts.

Modules
-------
data        loading, cleaning and station x day x slot aggregation
estimation  Poisson and negative binomial point estimators
bayes       Gamma-Poisson posterior, empirical Bayes and posterior predictive
inference   hypothesis tests, confidence intervals and multiple-testing corrections
risk        losses, Poisson GLM by IRLS, oracle excess-risk decomposition
montecarlo  vectorised Monte Carlo simulations with Monte Carlo errors
"""

__version__ = "0.1.0"

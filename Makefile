PYTHON ?= python
NOTEBOOKS := notebooks/01_step1_model.ipynb \
             notebooks/02_step2_estimation.ipynb \
             notebooks/03_step3_estimator_properties.ipynb \
             notebooks/04_step4_tests_intervals.ipynb \
             notebooks/05_step5_bayesian.ipynb \
             notebooks/06_step6_empirical_risk.ipynb \
             notebooks/07_step7_bias_variance.ipynb \
             notebooks/08_step8_regularization.ipynb \
             notebooks/09_step9_poisson_glm.ipynb \
             notebooks/10_step10_models_vs_ml.ipynb \
             notebooks/11_step11_mixtures_total.ipynb

.PHONY: help install data test notebooks clean

help:  ## List the available commands
	@grep -E '^[a-z]+:.*##' $(MAKEFILE_LIST) | awk -F':.*## ' '{printf "  make %-10s %s\n", $$1, $$2}'

install:  ## Install the package and its dependencies (editable)
	$(PYTHON) -m pip install -r requirements.txt

data:  ## Download the raw Citi Bike data into data/raw/
	$(PYTHON) scripts/download_data.py

test:  ## Run the unit tests
	$(PYTHON) -m pytest

notebooks:  ## Execute all notebooks in place, in order
	@for nb in $(NOTEBOOKS); do \
		$(PYTHON) -m jupyter nbconvert --to notebook --execute --inplace $$nb \
			--ExecutePreprocessor.timeout=3600 || exit 1; \
	done

clean:  ## Remove caches and build artefacts
	find . -name __pycache__ -not -path './data/*' -prune -exec rm -rf {} +
	rm -rf .pytest_cache src/*.egg-info build

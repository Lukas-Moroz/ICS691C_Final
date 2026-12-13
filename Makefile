PYTHON ?= python

.PHONY: reproduce env clean
reproduce:  ## regenerate every table, figure and number from data/frozen and compare with results/
	PYTHON=$(PYTHON) bash scripts/reproduce.sh

env:  ## create the conda environment for the analysis tier
	conda env create -f environment.yml

clean:
	rm -rf outputs

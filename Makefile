PYTHON ?= python

.DEFAULT_GOAL := help
.PHONY: help install run download clean-data model eda test

help:
	$(PYTHON) run_project.py --help

install:
	$(PYTHON) -m pip install -r requirements.txt

run:
	$(PYTHON) run_project.py

download:
	$(PYTHON) run_project.py --stage download

clean-data:
	$(PYTHON) run_project.py --stage clean

model:
	$(PYTHON) run_project.py --stage model

eda:
	$(PYTHON) run_project.py --stage eda

test:
	$(PYTHON) -m unittest discover -s tests -v

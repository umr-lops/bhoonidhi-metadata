#* Variables
SHELL := /usr/bin/env bash
PYTHON := python
PYTHONPATH := `pwd`

#* Installation
.PHONY: install
install:
	$(PYTHON) -m pip install -e ".[dev]"

.PHONY: pre-commit-install
pre-commit-install:
	pre-commit install

#* Formatters
.PHONY: codestyle
codestyle:
	ruff check --fix .
	black ./

.PHONY: formatting
formatting: codestyle

#* Linting
.PHONY: test
test:
	PYTHONPATH=$(PYTHONPATH) pytest -c pyproject.toml tests/

.PHONY: check-codestyle
check-codestyle:
	ruff check .
	black --check ./

.PHONY: mypy
mypy:
	mypy --strict src tests

.PHONY: lint
lint: test check-codestyle mypy

#* Cleaning
.PHONY: pycache-remove
pycache-remove:
	find . | grep -E "(__pycache__|\.pyc|\.pyo$$)" | xargs rm -rf

.PHONY: dsstore-remove
dsstore-remove:
	find . | grep -E ".DS_Store" | xargs rm -rf

.PHONY: mypycache-remove
mypy-cache-remove:
	rm -rf .mypy_cache .ruff_cache

.PHONY: pytestcache-remove
pytest-cache-remove:
	rm -rf .pytest_cache

.PHONY: build-remove
build-remove:
	rm -rf build/ dist/ *.egg-info src/*.egg-info

.PHONY: cleanup
cleanup: pycache-remove dsstore-remove mypy-cache-remove pytest-cache-remove coverage-remove

.PHONY: coverage-remove
coverage-remove:
	rm -f .coverage coverage.xml

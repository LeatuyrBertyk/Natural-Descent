PYTHON ?= python3
PYTEST ?= pytest
RUFF ?= ruff

.PHONY: help test validate figures pdf lint format check

help:
	@echo "Available targets:"
	@echo "  make test      - Run pytest unit and theorem test suite"
	@echo "  make validate  - Run numerical mathematical validation suite"
	@echo "  make figures   - Generate publication-quality SVG figures in docs/assets/"
	@echo "  make pdf       - Build docs/report.pdf from docs/report.md via Pandoc + XeLaTeX"
	@echo "  make lint      - Check code style and lint with ruff"
	@echo "  make format    - Format code with ruff"
	@echo "  make check     - Run lint, test, and validation checks"

test:
	PYTHONPATH=src $(PYTEST)

validate:
	PYTHONPATH=src $(PYTHON) scripts/run_validation.py

figures:
	PYTHONPATH=src $(PYTHON) scripts/generate_figures.py

pdf:
	PYTHONPATH=src:scripts $(PYTHON) scripts/build_report_pdf.py

lint:
	$(RUFF) check src tests scripts
	$(RUFF) format --check src tests scripts

format:
	$(RUFF) format src tests scripts

check: lint test validate

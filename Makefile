.PHONY: install data lint format test check

install:
	python -m pip install -e ".[dev]"

data:
	python -m bikeops.ingestion.download

lint:
	ruff check .
	ruff format --check .

format:
	ruff check --fix .
	ruff format .

test:
	pytest --cov --cov-report=term-missing

check: lint test

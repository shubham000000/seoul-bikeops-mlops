.PHONY: install data validate train notebook lint format test check

install:
	python -m pip install -e ".[dev]"
	./scripts/fix_macos_openmp.sh

data:
	python -m bikeops.ingestion.download

validate:
	python -m bikeops.validation.run

train: validate
	python -m bikeops.training.train

notebook:
	python -m pip install -e ".[notebook]"
	jupyter nbconvert --to notebook --execute --inplace notebooks/01_exploration.ipynb

lint:
	ruff check .
	ruff format --check .

format:
	ruff check --fix .
	ruff format .

test:
	pytest --cov --cov-report=term-missing

check: lint test

.PHONY: install pipeline data validate train mlflow notebook lint format test check

# the newest cryptography (needed by mlflow) has no wheel for Intel Macs; an older one does
install:
	python -m pip install --prefer-binary -e ".[dev]"
	./scripts/fix_macos_openmp.sh

# only what changed is re-run; `dvc push` then backs up data and models
pipeline:
	dvc repro
	dvc metrics diff

data:
	python -m bikeops.ingestion.download

validate:
	python -m bikeops.validation.run

train: validate
	python -m bikeops.training.train

# port 5000 is taken by AirPlay on macOS
mlflow:
	MLFLOW_DISABLE_TELEMETRY=true mlflow ui --backend-store-uri sqlite:///mlflow.db \
		--host 127.0.0.1 --port 5001 --workers 1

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

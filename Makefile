.PHONY: db actuals api install pipeline register evaluate promote rollback registry data validate train mlflow notebook lint format test check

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

# which model version serves predictions; add HORIZON=24 to act on one model only
H = $(if $(HORIZON),--horizon $(HORIZON))
registry:
	python -m bikeops.registry.cli status $(H)

register:
	python -m bikeops.registry.cli register $(H)

evaluate:
	python -m bikeops.registry.cli evaluate $(H)

promote:
	python -m bikeops.registry.cli promote $(H)

# make rollback HORIZON=24 REASON="errors doubled after release"
rollback:
	python -m bikeops.registry.cli rollback $(H) --reason "$(REASON)"

# local default only; override in the environment for anything else
BIKEOPS_DATABASE_URL ?= postgresql+psycopg://bikeops:bikeops@127.0.0.1:5432/bikeops
export BIKEOPS_DATABASE_URL

# start PostgreSQL in Docker and bring its tables up to date
db:
	docker compose up -d --wait db
	alembic upgrade head

# what really happened, so that saved forecasts can be scored
actuals:
	python -m bikeops.database.actuals

# interactive documentation: http://127.0.0.1:8000/docs
api:
	uvicorn api.main:app --host 127.0.0.1 --port 8000 --no-access-log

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

# the database tests are skipped unless `make db` is running
test:
	if docker compose exec -T db pg_isready -q 2>/dev/null; then \
		export TEST_DATABASE_URL=$(BIKEOPS_DATABASE_URL)_test; fi; \
	pytest --cov --cov-report=term-missing

check: lint test

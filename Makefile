.PHONY: app dashboards test-alerts monitor replay up-published audit test-fast refresh-data train-challenger prefect schedule up down deploy export constraints db actuals api install pipeline register evaluate promote rollback registry data validate train mlflow notebook lint format test check

# the newest cryptography (needed by mlflow) has no wheel for Intel Macs; an older one does
install:
	python -m pip install --prefer-binary -e ".[dev]" -c constraints.txt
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

# the whole system in Docker; the API is on port 8000 (API_PORT=8001 make up to change it)
up: export
	docker compose up -d --build --wait api

# Grafana on http://127.0.0.1:3000 and Prometheus on http://127.0.0.1:9090, next to `make up`
dashboards:
	docker compose --profile monitoring up -d --no-build --no-recreate --wait prometheus grafana

# do the alerts fire when they should, and only then?
test-alerts:
	docker compose --profile monitoring run --rm --no-deps -T --entrypoint promtool prometheus \
		check config /etc/prometheus/prometheus.yml
	docker compose --profile monitoring run --rm --no-deps -T --entrypoint promtool prometheus \
		test rules /etc/prometheus/alerts_test.yml

# the same with the image that CI tested and published, without building anything
up-published: export
	BIKEOPS_IMAGE=ghcr.io/shubham000000/seoul-bikeops-mlops:latest \
		docker compose up -d --no-build --pull always --wait api

# a week of simulated live traffic; run it again to continue with the next week
# more options: make replay ARGS="--days 30 --speed 24 --fresh"
replay:
	python -m pipelines.replay $(ARGS)

# did the last week change, and is the model still accurate? Web pages in reports/drift/
monitor:
	python -m pipelines.monitor $(ARGS)

# known vulnerabilities in the packages inside the image; needs `pip install pip-audit`
audit:
	docker compose run --rm --no-deps -T api pip freeze > .audit.txt
	pip-audit --no-deps --disable-pip -r .audit.txt

# stops the containers; saved forecasts and measurements stay in their volumes
down:
	docker compose --profile monitoring down

# copy the current champions to where the containers read them
export:
	python -m bikeops.inference.champions

# after `make promote` or `make rollback`: serve the new champions
release: export
	docker compose restart api
	docker compose up -d --wait api

# release, then check; if the check fails, the old models come back
deploy:
	python -m pipelines.deploy

# record the versions in use, after changing dependencies on purpose
constraints:
	./scripts/update_constraints.sh

# run one workflow now, without a server or schedule
refresh-data train-challenger:
	python -m pipelines.flows $@

# dashboard on http://127.0.0.1:4200, and in a second terminal: make schedule
prefect:
	PREFECT_HOME="$(CURDIR)/.prefect" PREFECT_SERVER_ANALYTICS_ENABLED=false DO_NOT_TRACK=1 \
		prefect server start --host 127.0.0.1 --port 4200

schedule:
	PREFECT_API_URL=http://127.0.0.1:4200/api python -m pipelines.serve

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

# no database, servers or training; about half a minute
test-fast:
	pytest -q tests/unit --ignore tests/unit/test_registry.py --ignore tests/unit/test_tracking.py

# the database tests are skipped unless `make db` is running
test:
	if docker compose exec -T db pg_isready -q 2>/dev/null; then \
		export TEST_DATABASE_URL=$(BIKEOPS_DATABASE_URL)_test; fi; \
	pytest --cov --cov-report=term-missing

check: lint test

app:
	streamlit run dashboard/app.py
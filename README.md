# Seoul BikeOps

End-to-end MLOps platform that forecasts **hourly citywide demand for Seoul's public bicycles (따릉이)**: data validation, leakage-safe features, experiment tracking, a model registry with champion/challenger promotion and rollback, a FastAPI prediction service, drift monitoring and CI/CD. Built to run at ₩0.

> **Status: Day 4.** Ingestion, exploratory analysis, data validation and the feature module are in, with tests. The sections below marked *planned* are not built yet.

## Problem

Given the weather and calendar for an hour, predict `rented_bike_count`, the number of bikes rented citywide that hour. This is time-series regression, so every split and feature respects time order.

## Data

[Seoul Bike Sharing Demand](https://archive.ics.uci.edu/dataset/560/seoul+bike+sharing+demand), UCI Machine Learning Repository (CC BY 4.0; Sathishkumar V E et al.). It covers 8,760 hourly rows from 2017-12-01 to 2018-11-30: weather, season, holiday and functioning-day flags.

```bash
make data   # downloads it and verifies its SHA-256
```

**Historical replay, disclosed.** The dataset is historical: there is no live feed. The "production" parts of this project (scheduled scoring, monitoring and drift alerts) run on a simulated stream that replays the held-out months hour by hour, as if they were arriving now. Metrics reported for that stream describe the replay, not a live deployment.

## Quick start

```bash
python3.11 -m venv .venv && source .venv/bin/activate
make install   # package + dev tools (ruff, pytest)
make data
make validate  # check data quality; bad batches go to data/quarantine/
make check     # lint + tests
make notebook  # optional: re-run the exploratory analysis
```

## Design decisions

- **Bad data stops the pipeline.** A batch with impossible values, missing hours or duplicates is quarantined with a JSON report, and the last good output stays in place. Suspect but recoverable readings, such as the 17 hours with 0% humidity, raise a warning instead.
- **Chronological 70 / 15 / 15 split.** Rows are never shuffled.
- **Seasonal-naive baseline.** Demand from the same hour a week earlier. Any model has to beat it.
- **No leakage.** Every demand feature is shifted by the forecast horizon before it is aggregated. A test corrupts all data after the forecast time and checks that no feature changes.

## Roadmap

| Stage | Tools | State |
|---|---|---|
| Ingestion, checksum-verified | pandas | ✅ done |
| Exploratory analysis ([notebook](notebooks/01_exploration.ipynb)) | matplotlib | ✅ done |
| Data validation with quarantine | Pandera | ✅ done |
| Data and pipeline versioning | DVC | planned |
| Features, leakage-tested | pandas | ✅ done |
| Training | scikit-learn, XGBoost, SHAP | planned |
| Experiment tracking and registry (champion/challenger, rollback) | MLflow | planned |
| Orchestration | Prefect | planned |
| Serving, prediction logging | FastAPI, PostgreSQL, SQLAlchemy, Alembic | planned |
| Monitoring and drift | Evidently, Prometheus, Grafana | planned |
| Dashboard | Streamlit | planned |
| Load testing | Locust | planned |
| Containers and CI/CD | Docker Compose, GitHub Actions | CI ✅, rest planned |

## Repository layout

```
src/bikeops/   ingestion · validation · features · training · evaluation
               registry · inference · monitoring · database
api/           FastAPI service          dashboard/   Streamlit app
pipelines/     Prefect flows            monitoring/  Prometheus + Grafana config
tests/         unit · integration · model · load
configs/  docs/  migrations/  notebooks/
params.yaml    all pipeline parameters
```

## License

Code: MIT. Data: CC BY 4.0, from the UCI Machine Learning Repository.

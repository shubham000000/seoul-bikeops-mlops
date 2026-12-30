# Seoul BikeOps

End-to-end MLOps platform that forecasts **hourly citywide demand for Seoul's public bicycles (따릉이)**: data validation, leakage-safe features, experiment tracking, a model registry with champion/challenger promotion and rollback, a FastAPI prediction service, drift monitoring and CI/CD. Built to run at ₩0.

Built with [Claude Code](https://claude.com/claude-code).

![The web page: a 24-hour forecast with the busiest and quietest hour](docs/images/app.png)

🌐 **[Try it in your browser](https://shubham000000.github.io/seoul-bikeops-mlops/)** · ▶️ **[Watch the 1-minute demo](https://youtu.be/ydse4UA6Sv4)**

**In short**

- **Accuracy:** 66% better than the best simple rule for the next hour, and 32% better a day ahead. Both assume a perfect weather forecast; see [Results](#results).
- **Safe updates:** a new model must pass quality gates, a person approves it, and a failed release is rolled back automatically.
- **Keeps working:** if the database stops, forecasts continue. See [load testing and recovery](docs/performance.md).
- **Tested:** about 200 tests, and every pull request trains the models and starts the whole system.

```mermaid
flowchart LR
    A[Data and checks] --> B[Training]
    B --> C[Model registry]
    C -->|quality gates and approval| D[Prediction API]
    D --> E[Web page]
    D --> F[(PostgreSQL)]
    F --> G[Drift checks]
    D --> H[Prometheus and Grafana]
    G -->|a person decides| B
```

## Problem

Given the weather and calendar for an hour, predict `rented_bike_count`, the number of bikes rented citywide that hour. This is time-series regression, so every split and feature respects time order.

## Data

[Seoul Bike Sharing Demand](https://archive.ics.uci.edu/dataset/560/seoul+bike+sharing+demand), UCI Machine Learning Repository (CC BY 4.0; Sathishkumar V E et al.). It covers 8,760 hourly rows from 2017-12-01 to 2018-11-30: weather, season, holiday and functioning-day flags.

```bash
make data   # downloads it and verifies its SHA-256
```

**Historical replay, disclosed.** The dataset is historical: there is no live feed. The "production" parts of this project (scheduled scoring, monitoring and drift alerts) run on a simulated stream that replays the held-out months hour by hour, as if they were arriving now. Metrics reported for that stream describe the replay, not a live deployment.

## Results

Mean absolute error in bikes per hour on the held-out test period (7 October to 30 November 2018, 1,218 open hours). The test period played no part in choosing features, settings or the model.

| Forecast | Best naive baseline | XGBoost, target-hour weather | XGBoost, only weather already observed |
|---|---|---|---|
| 1 hour ahead | 213.2 | **72.4** (−66%) | 66.3 (−69%) |
| 24 hours ahead | 213.2 | **145.4** (−32%) | 223.5 (+5%, worse than the baseline) |

How to read this:

- **Target-hour weather is a best case.** The dataset has observed weather, not forecasts, so that column assumes a perfect weather forecast. The last column assumes no forecast at all. A live system would land somewhere between them.
- **The day-ahead model needs a weather forecast.** Without one, repeating yesterday is slightly better.
- **90% prediction intervals** covered 95.0% (1 h) and 87.4% (24 h) of test hours.
- **One year of data.** Training covers winter to early autumn and the test is autumn only, so nothing here shows performance across years.

Full metrics, including peak hours and weekends, are in [reports/](reports/).

## Quick start

```bash
python3.11 -m venv .venv && source .venv/bin/activate
make install   # package + dev tools (ruff, pytest)
make pipeline  # download, validate, train; about two minutes the first time
make register  # the newest models become challengers
make promote   # they become champions if they pass every gate
make up        # API and database in Docker, http://127.0.0.1:8000/docs

# or, for development, the API outside Docker:
make db        # start PostgreSQL in Docker, to save forecasts (optional)
make actuals   # load the demand known before the replay
make api       # serve the champions; docs at http://127.0.0.1:8000/docs
make refresh-data      # run one workflow now
make train-challenger
make replay    # a week of simulated live traffic; again for the next week
make monitor   # did the last week change, and is the model still accurate?
make dashboards        # Grafana at http://127.0.0.1:3000, next to `make up`
make mlflow    # browse the tracked runs at http://127.0.0.1:5001
make app       # the web page, at http://localhost:8501, next to `make up`
make check     # lint + tests
make notebook  # optional: re-run the exploratory analysis
```

## Reproducible pipeline

`make pipeline` runs `dvc repro` on the stages in [dvc.yaml](dvc.yaml):

```
download → validate → train@1   (1 hour ahead)
                    → train@24  (24 hours ahead)
```

- **Only what changed runs again.** Changing a model setting retrains the models but does not touch the data. With nothing changed, nothing runs, and no new MLflow run is recorded.
- **Git and DVC share the work.** Git keeps the code, parameters, metrics and `dvc.lock`, which holds a hash of every input and output. DVC keeps the data and models themselves.
- **Going back to an old version:** `git checkout <commit>`, then `dvc checkout`. If the files are no longer in the local cache, use `dvc pull`, or `dvc repro` to rebuild them.
- **Checked:** a fresh clone, rebuilt on the same machine with the same package versions, produced byte-identical data and models.

The DVC remote is a folder next to the repository (`../seoul-bikeops-dvc-remote`), which keeps the project at ₩0. It is not shared online, so a new clone uses `dvc repro` rather than `dvc pull`.

Single steps can still be run directly with `make data`, `make validate` and `make train`. Afterwards, `make pipeline` brings `dvc.lock` up to date.

## Experiment tracking

Every training run is recorded in MLflow, in a local SQLite database (`mlflow.db`, not committed). There is one experiment per horizon. Each training run is a parent run, with a child run for every tuning trial, model and baseline.

| Question | Where the answer is |
|---|---|
| Which code? | `git_commit`, and `git_dirty` if there were uncommitted changes |
| Which data? | `data_sha256` of the validated dataset |
| Which settings and features? | run parameters, `params.yaml`, `features.json` |
| How good? | validation and test metrics, next to the best baseline |
| Which model? | the logged model, with its input schema, package versions and prediction interval |

Test metrics appear only on the parent run, so candidates cannot be picked by their test score. Set `MLFLOW_TRACKING_URI` to use a shared server instead. MLflow's usage reporting is switched off.

## Model registry

Each horizon has one registered model, whose versions carry aliases:

| Alias | Meaning |
|---|---|
| `champion` | serves predictions |
| `challenger` | newest trained model, waiting for a decision |
| `previous` | the champion before this one, ready for rollback |

```bash
make register                # newest training run becomes the challenger
make evaluate                # show the gates, move no alias
make promote                 # a person approves; refused if any gate fails
make rollback HORIZON=24 REASON="errors doubled after release"
make registry                # list versions and aliases
```

A challenger is promoted only if it passes every gate:

- **Traceable:** trained from committed code.
- **Beats the baseline:** validation MAE at least 10% below the best naive forecast.
- **Beats the champion:** at least 1% lower validation MAE, scored on the same data.
- **Peak hours:** peak-hour MAE at most 5% worse than the champion's.
- **Not rolled back before.**
- **Smoke test:** the stored model loads and gives finite, ordered forecasts.

The limits are in `params.yaml`. The gates use validation scores only: promoting by test score would gradually turn the test period into a second validation period. Promotion and rollback only move an alias, and the previous champion is smoke-tested before it is restored.

A champion and challenger scored on different data are refused as not comparable. The [retraining experiment](#retraining-and-rollback) compares both on new weeks, but the weekly workflow does not do this yet.

## Prediction API

`make api` serves the current champions, with interactive documentation at <http://127.0.0.1:8000/docs>.

| Method | Path | Purpose |
|---|---|---|
| GET | `/health/live` | the process is running |
| GET | `/health/ready` | models and history are loaded |
| GET | `/metrics` | measurements for Prometheus |
| POST | `/api/v1/predict` | forecast one hour |
| POST | `/api/v1/predict/batch` | forecast up to 100 hours |
| GET | `/api/v1/forecast` | the next 24 hours, from any past moment |
| GET | `/api/v1/predictions` | newest saved forecasts, with the actual demand once known |
| GET | `/api/v1/performance` | error of the saved forecasts, per model version |
| GET | `/api/v1/drift` | the newest weekly check of inputs, forecasts and accuracy |
| GET | `/api/v1/model` | versions being served, with their test scores |
| POST | `/api/v1/model/reload` | switch to the current champions (needs `BIKEOPS_ADMIN_TOKEN`) |

```bash
curl -X POST http://127.0.0.1:8000/api/v1/predict -H 'Content-Type: application/json' -d '{
  "forecast_time": "2018-11-30T18:00:00+09:00", "horizon_hours": 24,
  "weather": {"temperature_c": 6.5, "humidity_pct": 45, "wind_speed_ms": 1.4, "visibility_10m": 1800,
              "dew_point_c": -4.6, "solar_radiation_mj_m2": 0, "rainfall_mm": 0, "snowfall_cm": 0}}'
```

- **No training-serving skew.** The caller sends only the time, the weather forecast and the holiday flag. Past demand is looked up, and training and serving share `build_features`. Tests compare the two, and sending all 1,218 test hours through the API reproduced the reported 24 h MAE of 145.4.
- **No peeking.** Everything after the moment a forecast is made is cut off before features are computed, also for requests about the past.
- **Failures are contained.** Without a model the service starts, stays live and reports that it is not ready. A failed reload keeps the old models.
- **Traceable.** Every answer carries a request ID, which also appears in the JSON logs, and the version of the model that made it.
- **Latency:** median 41 ms and 95th percentile 56 ms for single requests sent one after another with saving switched on, on a 2018-era dual-core laptop that also runs the database. Many visitors at once: see [load testing](docs/performance.md).

Limits: it replays history up to 30 November 2018, assumes the service is open, and has no rate limiting yet.

## Prediction history

`make db` starts PostgreSQL 17 in Docker and applies the Alembic migrations. Every forecast is then saved with its interval, inputs, model version and request ID. Actual demand goes into a second table, because it is only known later.

- **The database is not a single point of failure.** Forecasts are saved after the answer is sent. If the database is down, forecasts continue, `/health/ready` reports `"prediction_log": "unavailable"`, and the unsaved rows are written to the log. Tested by stopping PostgreSQL while the API was running; it reconnected on its own.
- **Each hour counts once.** `/api/v1/performance` uses only the latest forecast per hour and model version, so an hour requested often cannot dominate the average. Closed hours are left out.
- **What it shows.** Replaying the test period through the API gives the same MAE as training (72.4 and 145.4). It also shows a negative bias: on average, forecasts are 23 bikes too low at 1 h and 82 too low at 24 h.
- **Tests use a real PostgreSQL**, in CI too, and refuse to run on a database whose name does not end in `_test`.

`/api/v1/forecast` is a demonstration and is not saved. The database password in `docker-compose.yml` is a local default, and the port only accepts connections from the same computer.

## Running in containers

`make up` exports the champions, builds the image and starts three services:

```
db (PostgreSQL) → setup (migrations, demand before the replay; runs once) → api
```

| Command | What it does |
|---|---|
| `make up` | start everything and wait until the API is ready |
| `python scripts/smoke_test.py` | ask for a forecast, check that it was saved and scored |
| `make deploy` | serve the new champions, check them, and roll back if the check fails |
| `make down` | stop; saved forecasts are kept |

- **Models are mounted, not baked in.** `make export` copies the champions into `models/champions/` and switches an index file last, so a reader never sees half an update. A promotion or rollback needs no new image, and serving does not depend on MLflow being up.
- **Same versions everywhere.** `constraints.txt` pins every package for training, the image and CI.
- **Least privilege.** The API runs as an ordinary user on a read-only file system without Linux capabilities, sees data and models read-only, and has a memory limit.
- **Checked on every pull request.** CI trains the models on a clean machine, passes them through the gates, starts the containers and runs the smoke test.

`make deploy` restarts the API, so it is unavailable for some seconds. `POST /api/v1/model/reload` switches without a restart, if `BIKEOPS_ADMIN_TOKEN` is set.

## Scheduled workflows

Three Prefect flows in [pipelines/flows.py](pipelines/flows.py):

| Flow | Schedule (Seoul time) | Steps |
|---|---|---|
| `refresh-data` | every day, 03:00 | download → validate → save actual demand |
| `monitor` | every day, 05:00 | compare the last week with the training period |
| `train-challenger` | Mondays, 04:00 | download → validate → train both models → register → quality gates |

Run one now with `make refresh-data` or `make train-challenger`. For the schedule, run `make prefect` (dashboard at <http://127.0.0.1:4200>) and, in a second terminal, `make schedule`.

- **DVC decides what, Prefect decides when.** Each data or training step runs its DVC stage, so unchanged work is skipped, and Prefect adds schedules, retries and a record of every run.
- **Only failures that may pass are retried.** Downloads and database writes are; rejected data is not. A failed validation stops the flow before training.
- **No automatic promotion.** A flow can prepare a challenger and report on the gates. A person runs `make promote`.
- **No overlaps.** One run at a time, because DVC locks the repository.

The dataset is a fixed historical file, so for now scheduled runs find nothing new and train nothing. The flows run on the computer where `make schedule` is running, and only while it is awake.

## Continuous integration and delivery

```
pull request → lint-and-test ─┐
             → system ────────┴→ merge to main → both again → publish
```

| Job | What it does |
|---|---|
| `lint-and-test` | style, data against `dvc.lock`, all tests, at least 90% coverage |
| `system` | trains, passes the gates, builds the image, starts everything, asks for a forecast |
| `publish` | only on `main` and only if both passed: pushes the image to GitHub's registry |
| `audit-image` | every Monday: known vulnerabilities in the packages inside the image |

- **Build once.** `publish` uploads the very image that `system` tested, instead of building another.
- **Traceable versions.** Each image is tagged `sha-<commit>` and labelled with the full commit. `latest` follows `main`.
- **Few permissions.** Jobs may only read the repository; only `publish` may write packages, and it runs no code from dependencies.
- **Code and models are released separately.** The image has no model in it. `make up-published` runs the published image with your own champions.

## Simulated live traffic

There is no live feed, so `make replay` plays the test period (from 7 October 2018) as if it were happening now. Each simulated hour, the demand of that hour is stored, then the running API is asked for the next hour and the same hour tomorrow. Accuracy therefore builds up only as demand becomes known. Each run covers a week and continues where the last one ended.

```bash
make replay                                      # one week, as fast as possible
make replay ARGS="--days 30 --speed 24 --fresh"  # start over, one simulated day per second
```

The whole period, 2,603 forecasts without a failed request, for two kinds of weather input:

| Weather the model is given | MAE, 1 h ahead | MAE, 24 h ahead |
|---|---|---|
| Perfect forecasts (`--weather-error 0`) | 72.4 | 144.6 |
| Forecasts with assumed errors (default) | 73.0 | 158.7 |

The second row is closer to real use. Its errors, such as 1.5 °C for tomorrow's temperature, are assumptions set in `params.yaml`, not measurements. The 24 h figures cover slightly fewer hours than the test set, because the first day has no forecast made the day before.

The API reads past demand from the dataset file and cuts it off at the time each forecast is made. The replay does not feed it that history.

## Drift monitoring

`make monitor` compares the last seven days of saved forecasts with the training period, one check per model version. It covers the weather the model was given, its forecasts, the actual demand and its accuracy. The result goes to the database and `/api/v1/drift`, and Evidently writes a page per model to `reports/drift/`.

| Status | Meaning | What to do |
|---|---|---|
| `ok` | the week looks like training weeks did | nothing |
| `drift` | a column is more unusual than 99% of training weeks | look at the data source and the season |
| `degraded` | less than 10% better than repeating yesterday | consider retraining |
| `not_enough_data` | under 120 forecasts | wait |

- **Limits come from the data.** Any single week differs from a year of mixed seasons. A fixed limit of 0.1 (Wasserstein distance), Evidently's default for large samples, marked 93% of the columns in ordinary *training* weeks as drifted. With the limits used here, 8% of training weeks have any drifted column, and none of the 15 weeks after training do.
- **Drift alone does not call for retraining.** Seasons change every year. Lost accuracy does, and it is measured against repeating yesterday over the same hours, because the size of the error also changes with the season.
- **What it catches.** In all 15 weeks: Fahrenheit instead of Celsius, wind in km/h, visibility in metres, humidity as a fraction, and dead wind, light and visibility sensors.
- **What it misses.** A thermometer stuck at one value (0 of 15 weeks), one that reads 10 °C too high (3 of 15) and demand cut in half (0 of 15) stay inside the range of a normal year. With a single year of data, a week cannot be compared with the same week of another year.

**What it found in the replay.** The 1 h model was 53% to 72% better than repeating yesterday in every week that could be scored. The 24 h model was `degraded` in four of five such weeks. In the weak weeks its forecasts were about 90 to 150 bikes too low on average. Retraining helps a little (see below), but this is not solved yet.

## Operational monitoring

After `make up`, `make dashboards` starts Prometheus (<http://127.0.0.1:9090>) and Grafana (<http://127.0.0.1:3000>, no login, view only). `make down` stops everything.

![Grafana dashboard during a replay: the API is ready, the 24-hour model is reported as degraded, and an alert remains from a database outage tried minutes earlier](docs/images/dashboard.png)

One page answers three questions: is it working, how fast is it, and are the models still good? Every 15 seconds Prometheus reads `/metrics`: requests, errors, response times, forecasts per model version, forecasts that could not be saved, and the result of the newest drift check.

| Alert | Condition | Severity |
|---|---|---|
| `ApiDown`, `ApiNotReady` | no answer, or no models, for 1 minute | critical |
| `ManyErrors` | over 5% of requests fail, with at least 10 requests | critical |
| `SlowForecasts` | 5% of forecasts take over 0.5 s, for 5 minutes | warning |
| `DatabaseDown`, `ForecastsNotSaved` | forecasts continue, but the history has gaps | warning |
| `ModelDegraded`, `DataDrift` | result of `make monitor` | warning |

- **Alerts are tested** (`make test-alerts`, and in CI): they fire when they should, and stay silent for a short restart, one failed request on a quiet day, or mistakes made by the caller.
- **Tried for real.** With PostgreSQL stopped for over three minutes, all 186 requests were answered. `ForecastsNotSaved` fired within 16 seconds and `DatabaseDown` after about two minutes.
- **A limited number of series.** Labels use route templates and model versions, never raw paths or IDs, so made-up addresses cannot fill the storage. Measurements are kept for 15 days or 500 MB.
- **Dashboards are code.** They are files in [monitoring/](monitoring/), checked against the metrics that exist.

Alerts are only shown on the two pages; nothing is sent by email or chat. The pages are reachable from this computer only.

## Retraining and rollback

`python scripts/retrain_experiment.py` compares three ways to update the 24 h model, on six weeks before the test period:

| Method | Mean absolute error |
|---|---|
| Never replaced | 204.8 |
| Replaced every week | 197.4 |
| Replaced only if at least 1% better on the last week | 199.1 |

Six weeks are too few to separate the last two. Testing first is still the safer choice, because one week of bad data could produce a broken model.

`make deploy` puts the approved models into use and asks for a forecast. If that fails, the model that changed is rolled back and the old one is served again. Tried with a version made to fail the check: the old model was back after about 80 seconds.

The check only asks the 24 h model for a forecast.

## Web page

`make app` opens a page made with Streamlit. It only talks to the API.

- **Forecast:** the 24 hours of any day in 2018 up to 30 November, with the busiest and quietest hour.
- **What if:** change temperature, humidity and rain, and see the effect. These forecasts are not saved, because made-up weather would spoil the accuracy numbers.
- **Model health:** the error of each model next to that of repeating yesterday.

The model reacts to whether it rains, but hardly to how much. Training included only 5 hours with 20 mm of rain or more, so forecasts for heavy rain are unreliable.

## Explaining the forecasts

`python scripts/explain_model.py` splits each day-ahead forecast into the effect of every input (SHAP values).

![Bar chart: demand 24 hours and one week earlier move the forecast most, followed by temperature and humidity](docs/images/shap.png)

On Thursday 8 November at 18:00, humidity (−596 bikes) and rain (−397) brought the forecast down to 38 bikes; 40 were rented. SHAP shows what the model uses, not what causes demand: humidity may partly stand in for rain.

## Design decisions

- **Bad data stops the pipeline.** A batch with impossible values, missing hours or duplicates is quarantined with a JSON report, and the last good output stays in place. Suspect but recoverable readings, such as the 17 hours with 0% humidity, raise a warning instead.
- **Chronological 70 / 15 / 15 split.** Rows are never shuffled.
- **Three naive baselines.** The latest known demand, the same hour yesterday and the same hour last week. Models are compared with the strongest of them, and CI fails if XGBoost does not beat every baseline by at least 10% on validation.
- **Walk-forward tuning.** Settings are chosen on expanding windows inside the training period, with a gap for demand that would not be known yet.
- **No leakage.** Every demand feature is shifted by the forecast horizon before it is aggregated. A test corrupts all data after the forecast time and checks that no feature changes.

## What is included

| Stage | Tools | State |
|---|---|---|
| Ingestion, checksum-verified | pandas | ✅ done |
| Exploratory analysis ([notebook](notebooks/01_exploration.ipynb)) | matplotlib | ✅ done |
| Data validation with quarantine | Pandera | ✅ done |
| Data and pipeline versioning | DVC | ✅ done |
| Features, leakage-tested | pandas | ✅ done |
| Training and evaluation | scikit-learn, XGBoost | ✅ done |
| Explainability | SHAP values from XGBoost | ✅ done |
| Experiment tracking | MLflow | ✅ done |
| Model registry (champion/challenger, rollback) | MLflow | ✅ done |
| Orchestration | Prefect | ✅ done |
| Prediction API | FastAPI | ✅ done |
| Prediction history and scoring | PostgreSQL, SQLAlchemy, Alembic | ✅ done |
| Simulated live traffic | httpx | ✅ done |
| Drift and accuracy monitoring | Evidently | ✅ done |
| Operational monitoring and alerts | Prometheus, Grafana | ✅ done |
| Web page | Streamlit | ✅ done |
| Load testing and recovery ([docs/performance.md](docs/performance.md)) | Locust | ✅ done |
| Containers | Docker Compose | ✅ done |
| Automated tests ([docs/testing.md](docs/testing.md)) | pytest, Hypothesis | ✅ done |
| CI: tests, and the full system in containers | GitHub Actions | ✅ done |
| CD: publish the tested image | GitHub Actions, GHCR | ✅ done |


## Repository layout

```
src/bikeops/   ingestion · validation · features · training · evaluation
               registry · inference · monitoring · database
api/           FastAPI service          dashboard/   Streamlit app
pipelines/     Prefect flows            monitoring/  Prometheus + Grafana config
tests/         unit · integration · model · load
scripts/  docs/  migrations/  notebooks/
params.yaml    all pipeline parameters
```

## What I learned

- The hardest part was making the API fast without changing its answers. A whole-day forecast took 22 seconds with 50 visitors, because the same features were calculated 24 times. Now they are calculated once, the median wait is under 1 second, and the forecasts are exactly the same.
- I was surprised that a model can look good on average and still have bad weeks. The day-ahead model beats the best simple rule by 32% over the whole test period, but in some weeks it was hardly better than repeating yesterday. I only saw this because I checked every week separately.
- With more time, I would use real weather forecasts and more than one year of data. The model has seen only 5 hours of very heavy rain, so I do not trust its forecasts for such days.


## License

Code: MIT. Data: CC BY 4.0, from the UCI Machine Learning Repository.

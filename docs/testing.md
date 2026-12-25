# Testing

```bash
make test-fast   # rules and calculations, no database or servers needed
make test-alerts # alert rules, with Prometheus' own test tool; needs Docker
make test        # everything; the database tests need `make db` or `make up`
```

CI runs everything on each pull request, requires 90% coverage (lines and branches), and in a second job trains the models, starts the containers, asks for a forecast, and checks the alerts and the dashboard.

| Folder | What it checks |
|---|---|
| `tests/unit` | calculations by hand, data rules, features, gates |
| `tests/unit/test_properties.py` | rules that must hold for any input, on generated data |
| `tests/integration` | API, PostgreSQL, MLflow, Prefect and the `make` commands |
| `tests/model` | the model beats the baselines, and reacts sensibly to rain, frost and time of day; the drift check notices broken inputs |

## Failure scenarios

| What goes wrong | What should happen | Test |
|---|---|---|
| Impossible humidity, missing hours | batch quarantined, last good table kept | `test_commands.py::test_validate_command` |
| The download fails or the file has changed | existing file kept, then retried | `test_download.py`, `test_flows.py` |
| A new model is worse than the champion | promotion refused | `test_registry.py::test_full_lifecycle` |
| A released model must be withdrawn | previous champion restored, bad version blocked | `test_registry.py::test_full_lifecycle` |
| Models are missing or damaged at startup | API stays up and reports "not ready" | `test_commands.py::test_api_starts_when_the_exported_models_are_unusable` |
| The database is down | forecasts continue, unsaved rows go to the log | `test_database.py::test_forecasts_continue_without_the_database` |
| The API, database or models stop working | an alert, and silence when all is well | `monitoring/prometheus/alerts_test.yml` |
| Input data drifts, or a sensor breaks | the check names the column | `test_drift.py`, `test_drift_detection.py` |
| Forecasts lose their accuracy | reported as `degraded` | `test_monitor.py::test_a_useless_model_is_reported` |
| A deployed model fails its smoke test | automatic rollback | planned, with retraining |

## Do the tests notice bugs?

A test that cannot fail is worthless. On 25 December 2026, twelve bugs were planted one at a time in a copy of the code, and the related tests were run. All twelve were caught:

- features use demand from the hour being forecast
- the API reads demand from after the forecast was made
- closed hours count as zero demand, or are scored
- negative forecasts
- rejected data is published, or a bad download replaces a good file
- a worse model is promoted
- a rollback keeps the bad version
- models can be reloaded without the token
- batch answers come back in the wrong order
- a failed pipeline step is ignored

This was a one-off check of chosen bugs, not a full mutation test.

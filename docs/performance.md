# Load testing and recovery

Measured with [Locust](../tests/load/locustfile.py) for 30 seconds on a dual-core laptop with 8 GB of memory. The laptop also ran the database and Locust itself. Each visitor waits 1 to 3 seconds between requests.

| Request | Visitors | Median before | Median after | 95% after |
|---|---|---|---|---|
| One hour | 10 | 110 ms | 35 ms | 460 ms |
| Whole day | 10 | 3,200 ms | 81 ms | 650 ms |
| One hour | 50 | 4,000 ms | 550 ms | 5000 ms |
| Whole day | 50 | 22,309 ms (1 finished) | 850 ms | 4900 ms |

No request failed.

**What was slow:** the features were calculated again for every forecast, 24 times for a whole day.
**What changed:** they are calculated once and then looked up, and each request uses one calculation thread. The forecasts did not change.

## Recovery

| Failure | What happens |
|---|---|
| Database stops | Forecasts continue. Unsaved ones are counted and written to the log. |
| Database returns | Saving works again without a restart. |
| API crashes | Docker restarts it. |

**Limits:** results vary with what else the laptop is doing, and one laptop is not a production server.
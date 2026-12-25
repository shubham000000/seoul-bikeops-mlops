"""Check that Prometheus reads the API, and that Grafana can show every panel.

python scripts/check_monitoring.py      after `make up dashboards`
"""

import json
import os
import time
import urllib.parse
import urllib.request

PROMETHEUS = f"http://127.0.0.1:{os.environ.get('PROMETHEUS_PORT', 9090)}"
GRAFANA = f"http://127.0.0.1:{os.environ.get('GRAFANA_PORT', 3000)}"


def get(url: str) -> dict:
    with urllib.request.urlopen(url, timeout=10) as response:
        return json.load(response)


def query(expression: str) -> list:
    answer = get(f"{PROMETHEUS}/api/v1/query?" + urllib.parse.urlencode({"query": expression}))
    return answer["data"]["result"]  # a query that is not valid answers with HTTP 400


def main() -> None:
    for _ in range(30):  # the first measurement takes up to 15 seconds
        if query('up{job="api"} == 1 and on(instance) bikeops_ready == 1'):
            break
        time.sleep(2)
    else:
        raise SystemExit("Prometheus does not see a ready API")
    panels = get(f"{GRAFANA}/api/dashboards/uid/bikeops")["dashboard"]["panels"]
    queries = [t["expr"] for p in panels for t in p.get("targets", [])]
    for expression in queries:
        query(expression)
    print(f"OK: the API is measured, and all {len(queries)} dashboard queries are valid")


if __name__ == "__main__":
    main()

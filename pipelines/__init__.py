"""Prefect flows. Prefect is configured here, before anything imports it."""

import os

from bikeops.config import ROOT

for _name in ("PREFECT_SERVER_ANALYTICS_ENABLED", "PREFECT_CLOUD_ENABLE_ORCHESTRATION_TELEMETRY"):
    os.environ.setdefault(_name, "false")
os.environ.setdefault("DO_NOT_TRACK", "1")
# keep its files in the project, not in the home folder
os.environ.setdefault("PREFECT_HOME", str(ROOT / ".prefect"))

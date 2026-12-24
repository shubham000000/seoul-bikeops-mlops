"""Run the flows on a schedule, until stopped. Needs a Prefect server (`make prefect`)."""

from prefect import serve
from prefect.schedules import Cron

from bikeops.config import load_params
from pipelines.flows import FLOWS


def deployments() -> list:
    config = load_params()["orchestration"]
    return [
        flow.to_deployment(
            name="scheduled",
            schedule=Cron(config["schedules"][name], timezone=config["timezone"]),
            # a slow run must not overlap with the next one
            concurrency_limit=1,
        )
        for name, flow in FLOWS.items()
    ]


if __name__ == "__main__":
    # limit=1: both flows use DVC, which locks the repository
    serve(*deployments(), limit=1)

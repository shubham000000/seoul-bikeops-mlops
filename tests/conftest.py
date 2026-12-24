from pathlib import Path

import pytest

import pipelines  # noqa: F401  sets Prefect's options before any test imports Prefect

pytest_plugins = ["tests.registry_fixtures"]

ROOT = Path(__file__).resolve().parents[1]
RAW_CSV = ROOT / "data" / "raw" / "seoul_bike_data.csv"

HEADER = (
    "Date,Rented Bike Count,Hour,Temperature(°C),Humidity(%),Wind speed (m/s),"
    "Visibility (10m),Dew point temperature(°C),Solar Radiation (MJ/m2),Rainfall(mm),"
    "Snowfall (cm),Seasons,Holiday,Functioning Day"
)
ROWS = [
    # deliberately out of order, to check that the loader sorts
    "02/12/2017,300,0,-1.0,40,1.0,2000,-10.0,0,0,0,Winter,No Holiday,Yes",
    "01/12/2017,254,0,-5.2,37,2.2,2000,-17.6,0,0,0,Winter,No Holiday,Yes",
    "01/12/2017,204,1,-5.5,38,0.8,2000,-17.6,0,0,0,Winter,No Holiday,Yes",
    "25/12/2017,0,23,-3.0,50,0.5,1500,-12.0,0,0,0.4,Winter,Holiday,No",
]


def write_csv(path: Path, header: str = HEADER, rows: list[str] = ROWS) -> Path:
    # the real file is Latin-1, so the fixture is too
    path.write_text("\n".join([header, *rows]) + "\n", encoding="latin-1")
    return path


@pytest.fixture
def sample_csv(tmp_path: Path) -> Path:
    return write_csv(tmp_path / "sample.csv")


def hourly_rows(n: int = 48) -> list[str]:
    """A valid raw batch: ``n`` consecutive hours from 1 December 2017."""
    return [
        f"{1 + i // 24:02d}/12/2017,{200 + i},{i % 24},-5.2,37,2.2,2000,-17.6,0,0,0,"
        "Winter,No Holiday,Yes"
        for i in range(n)
    ]


@pytest.fixture
def valid_csv(tmp_path: Path) -> Path:
    return write_csv(tmp_path / "valid.csv", rows=hourly_rows())

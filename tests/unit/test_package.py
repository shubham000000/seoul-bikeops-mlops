import subprocess
import sys

import bikeops
from tests.conftest import ROOT


def test_package_imports():
    assert bikeops.__version__


def test_the_api_needs_none_of_the_tools_left_out_of_its_image():
    code = (
        "import sys, api.main\n"
        "print(sorted({'dvc', 'evidently', 'httpx', 'prefect'} & set(sys.modules)))"
    )
    env = {"PYTHONPATH": f"{ROOT}/src:{ROOT}", "MLFLOW_DISABLE_TELEMETRY": "true"}
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True, env=env
    ).stdout
    assert out.strip() == "[]"

"""Put a new model into use, and bring the old one back if the new one does not work.

python -m pipelines.deploy
"""

import json
import subprocess
import sys
from collections.abc import Callable

from bikeops.config import ROOT

CHAMPIONS = ROOT / "models" / "champions" / "champions.json"


def deploy(release: Callable, check: Callable, restore: Callable) -> bool:
    """Returns True if the new model stays in use."""
    try:
        release()
        check()
    except Exception as problem:
        print(f"the new model failed: {problem}")
        restore()
        return False
    return True


def run(*command: str) -> None:
    subprocess.run(command, cwd=ROOT, check=True)


def versions_in_use() -> dict[str, str]:
    """For example {"1": "1", "24": "2"}: the 24-hour model is version 2."""
    if not CHAMPIONS.exists():
        return {}
    models = json.loads(CHAMPIONS.read_text(encoding="utf-8"))
    return {horizon: model["version"] for horizon, model in models.items()}


def main() -> int:
    before = versions_in_use()

    def restore():
        for horizon, version in versions_in_use().items():
            if horizon in before and version != before[horizon]:
                run("make", "rollback", f"HORIZON={horizon}", "REASON=failed after release")
        run("make", "release")

    worked = deploy(
        release=lambda: run("make", "release"),
        check=lambda: run(sys.executable, "scripts/smoke_test.py"),
        restore=restore,
    )
    print("the new model is in use" if worked else "the old model is back in use")
    return 0 if worked else 1


if __name__ == "__main__":
    sys.exit(main())

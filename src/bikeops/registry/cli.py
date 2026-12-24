"""Manage which model version serves predictions.

    python -m bikeops.registry.cli status
    python -m bikeops.registry.cli register             newest training run becomes the challenger
    python -m bikeops.registry.cli evaluate             run the quality gates, change nothing
    python -m bikeops.registry.cli promote              challenger becomes champion if it passes
    python -m bikeops.registry.cli rollback --horizon 24 --reason "..."

All but rollback cover every horizon unless --horizon is given. Exit status 1 means refused.
"""

import argparse
import logging
import os
import sys
import warnings

from bikeops.config import load_params
from bikeops.registry.gates import Gate
from bikeops.registry.registry import PromotionRefused, Registry, RegistryError
from bikeops.training.tracking import configure


def parse(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="bikeops.registry.cli")
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("status", "register", "evaluate", "promote"):
        commands.add_parser(name).add_argument("--horizon", type=int)
    rollback = commands.add_parser("rollback")
    rollback.add_argument("--horizon", type=int, required=True)
    rollback.add_argument("--reason", required=True)
    return parser.parse_args(argv)


def show(gates: list[Gate]) -> None:
    for g in gates:
        print(f"  {'PASS' if g.passed else 'FAIL'}  {g.name:<16} {g.detail}")


def run(args: argparse.Namespace, registry: Registry) -> bool:
    """Carry out one command for one horizon; False means it was refused."""
    if args.command == "status":
        versions = registry.versions()
        for v, aliases in versions:
            note = (
                f"  rolled back: {v.tags['rollback_reason']}" if "rolled_back_at" in v.tags else ""
            )
            print(f"  version {v.version}  {', '.join(aliases) or '-':<12} run {v.run_id}{note}")
        if not versions:
            print("  nothing registered yet")
    elif args.command == "register":
        version = registry.register_latest()
        print(f"  version {version.version} is the {', '.join(version.aliases) or 'newest'}")
    elif args.command == "evaluate":
        version, gates = registry.evaluate()
        print(f"  challenger: version {version.version}")
        show(gates)
        return all(g.passed for g in gates)
    elif args.command == "promote":
        version, gates = registry.promote()
        show(gates)
        print(f"  PROMOTED: version {version.version} is now the champion")
    elif args.command == "rollback":
        restored, withdrawn = registry.rollback(args.reason)
        print(f"  ROLLED BACK: version {withdrawn.version} -> version {restored.version}")
    return True


def main(argv: list[str]) -> int:
    args = parse(argv)
    # keep MLflow's progress bars and hints out of the gate results
    os.environ.setdefault("MLFLOW_ENABLE_ARTIFACTS_PROGRESS_BAR", "false")
    logging.getLogger("mlflow").setLevel(logging.ERROR)
    warnings.filterwarnings("ignore", module="mlflow")
    params = load_params()
    configure(params)
    ok = True
    for horizon in [args.horizon] if args.horizon else params["forecast"]["horizons_hours"]:
        name = f"{params['tracking']['experiment']}-{horizon}h"
        print(name)
        try:
            ok &= run(args, Registry(name, params["registry"]))
        except PromotionRefused as exc:
            show(exc.gates)
            print("  REFUSED: the champion stays in place")
            ok = False
        except RegistryError as exc:
            print(f"  ERROR: {exc}")
            ok = False
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

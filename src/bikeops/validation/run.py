"""Validate the raw batch, then either publish it or quarantine it.

    python -m bikeops.validation.run [raw.csv]

A valid batch is written to data/processed/. An invalid one is copied, untouched, to
data/quarantine/ next to a JSON report, the last good processed file stays in place, and the
command exits with status 1 so that any pipeline running it stops.
"""

import hashlib
import json
import shutil
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd
import pandera.errors

from bikeops.config import ROOT, load_params
from bikeops.ingestion import load_raw
from bikeops.validation.schema import build_schema, find_warnings

MAX_EXAMPLES = 5


class BatchRejected(RuntimeError):
    def __init__(self, folder: Path, errors: list[dict[str, Any]]):
        self.folder = folder
        self.errors = errors
        super().__init__(f"batch rejected with {len(errors)} error(s); see {folder}")


def validate_batch(
    raw: Path, out: Path, quarantine: Path, max_missing_fraction: float
) -> tuple[pd.DataFrame, list[str]]:
    """Return the validated frame and its warnings, or raise ``BatchRejected``."""
    try:
        df = build_schema(max_missing_fraction).validate(load_raw(raw), lazy=True)
    except pandera.errors.SchemaErrors as exc:
        errors = _summarise(exc.failure_cases)
        raise BatchRejected(_quarantine(raw, quarantine, errors), errors) from exc
    except ValueError as exc:  # the loader could not parse the file at all
        errors = [{"column": None, "check": "load", "failures": 1, "examples": [str(exc)]}]
        raise BatchRejected(_quarantine(raw, quarantine, errors), errors) from exc

    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    df.to_csv(tmp, index=False)
    tmp.replace(out)  # readers never see a half-written file
    return df, find_warnings(df)


def _summarise(cases: pd.DataFrame) -> list[dict[str, Any]]:
    """One entry per broken rule, instead of one per bad cell."""
    # a table-wide check reports every cell of a bad row; it belongs to no single column
    column = cases["column"].astype(object).where(cases["schema_context"].eq("Column"), "")
    errors = []
    for (name, check), group in cases.assign(column=column).groupby(
        ["column", "check"], sort=False
    ):
        rows = group["index"].dropna()
        errors.append(
            {
                "column": name or None,
                "check": str(check),
                "failures": int(rows.nunique()) or 1,
                "examples": [str(v) for v in group["failure_case"].head(MAX_EXAMPLES)],
            }
        )
    return errors


def _quarantine(raw: Path, quarantine: Path, errors: list[dict[str, Any]]) -> Path:
    now = datetime.now(UTC)
    digest = hashlib.sha256(raw.read_bytes()).hexdigest()
    folder = quarantine / f"{now:%Y%m%dT%H%M%SZ}_{digest[:8]}"
    folder.mkdir(parents=True, exist_ok=True)
    shutil.copy2(raw, folder / raw.name)
    report = {
        "source": raw.name,
        "sha256": digest,
        "rejected_at": now.isoformat(),
        "errors": errors,
    }
    (folder / "report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return folder


def main(argv: list[str]) -> int:
    data = load_params()["data"]
    raw = Path(argv[0]) if argv else ROOT / data["raw_path"]
    try:
        df, warnings = validate_batch(
            raw,
            out=ROOT / data["processed_path"],
            quarantine=ROOT / data["quarantine_dir"],
            max_missing_fraction=data["max_missing_fraction"],
        )
    except BatchRejected as exc:
        print(f"REJECTED: {exc}", file=sys.stderr)
        for e in exc.errors:
            where = e["column"] or "table"
            print(f"  {where}: {e['check']} ({e['failures']} failures)", file=sys.stderr)
        return 1
    for w in warnings:
        print(f"WARNING: {w}")
    print(f"OK: {len(df)} hourly rows validated")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

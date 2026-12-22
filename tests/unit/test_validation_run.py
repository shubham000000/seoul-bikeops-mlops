import json

import pandas as pd
import pytest

from bikeops.config import load_params
from bikeops.validation.run import BatchRejected, main, validate_batch
from bikeops.validation.schema import build_schema
from tests.conftest import HEADER, hourly_rows, write_csv


@pytest.fixture
def run(tmp_path):
    out, quarantine = tmp_path / "processed" / "out.csv", tmp_path / "quarantine"

    def _run(raw):
        return validate_batch(raw, out, quarantine, max_missing_fraction=0.01)

    _run.out, _run.quarantine = out, quarantine
    return _run


def bad_humidity_csv(path):
    rows = hourly_rows()
    rows[3] = rows[3].replace(",37,", ",150,")
    rows[4] = rows[4].replace(",37,", ",180,")
    return write_csv(path, rows=rows)


def test_valid_batch_is_published(run, valid_csv):
    df, warnings = run(valid_csv)
    assert len(df) == 48
    assert warnings == []
    assert not run.quarantine.exists()


def test_published_file_reads_back_as_the_same_table(run, valid_csv):
    df, _ = run(valid_csv)
    again = build_schema(0.01).validate(pd.read_csv(run.out))
    pd.testing.assert_frame_equal(again, df)


def test_bad_batch_is_quarantined_with_report(run, tmp_path):
    raw = bad_humidity_csv(tmp_path / "bad.csv")
    with pytest.raises(BatchRejected) as exc:
        run(raw)
    folder = exc.value.folder
    assert (folder / "bad.csv").read_bytes() == raw.read_bytes()
    [error] = json.loads((folder / "report.json").read_text(encoding="utf-8"))["errors"]
    assert error["column"] == "humidity_pct"
    assert error["failures"] == 2
    assert error["examples"] == ["150.0", "180.0"]
    assert not run.out.exists()


def test_table_wide_failure_counts_rows_not_cells(run, tmp_path):
    rows = hourly_rows()
    del rows[5:8]
    with pytest.raises(BatchRejected) as exc:
        run(write_csv(tmp_path / "gap.csv", rows=rows))
    [error] = exc.value.errors
    assert error["check"] == "gap or disorder in hourly rows"
    assert error["column"] is None
    assert error["failures"] == 1


def test_rejection_keeps_the_last_good_output(run, valid_csv, tmp_path):
    run(valid_csv)
    good = run.out.read_bytes()
    with pytest.raises(BatchRejected):
        run(bad_humidity_csv(tmp_path / "bad.csv"))
    assert run.out.read_bytes() == good


def test_unparseable_file_is_quarantined(run, tmp_path):
    raw = write_csv(tmp_path / "broken.csv", header=HEADER.replace("Hour", "Time"))
    with pytest.raises(BatchRejected) as exc:
        run(raw)
    assert exc.value.errors[0]["check"] == "load"
    assert "Hour" in exc.value.errors[0]["examples"][0]


def test_cli_exit_codes(tmp_path, valid_csv, monkeypatch, capsys):
    monkeypatch.setattr("bikeops.validation.run.ROOT", tmp_path)
    assert main([str(valid_csv)]) == 0
    assert (tmp_path / load_params()["data"]["processed_path"]).exists()
    assert main([str(bad_humidity_csv(tmp_path / "bad.csv"))]) == 1
    assert "humidity_pct" in capsys.readouterr().err

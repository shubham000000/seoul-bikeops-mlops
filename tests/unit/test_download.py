import io
import zipfile

import pytest

from bikeops.ingestion.download import MEMBER, ChecksumMismatch, extract_csv, sha256


def _zip(content: bytes) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr(MEMBER, content)
    return buf.getvalue()


def test_extract_returns_csv_when_checksum_matches():
    data = b"a,b\n1,2\n"
    assert extract_csv(_zip(data), expected_sha256=sha256(data)) == data


def test_extract_rejects_changed_file():
    with pytest.raises(ChecksumMismatch):
        extract_csv(_zip(b"tampered"), expected_sha256=sha256(b"original"))

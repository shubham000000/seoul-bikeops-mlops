import io
import threading
import urllib.error
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from bikeops.ingestion.download import MEMBER, ChecksumMismatch, download, extract_csv, sha256
from tests.conftest import RAW_CSV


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


@pytest.fixture
def serve():
    """Starts a local web server that gives one fixed answer."""
    servers = []

    def start(status: int, content: bytes) -> str:
        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                self.send_response(status)
                self.end_headers()
                self.wfile.write(content)

            def log_message(self, *args):
                pass

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        servers.append(server)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        return f"http://127.0.0.1:{server.server_port}/data.zip"

    yield start
    for server in servers:
        server.shutdown()
        server.server_close()


@pytest.mark.skipif(not RAW_CSV.exists(), reason="raw data not downloaded")
def test_download_saves_the_expected_file(serve, tmp_path):
    out = tmp_path / "new" / "raw.csv"
    download(out, serve(200, _zip(RAW_CSV.read_bytes())))
    assert out.read_bytes() == RAW_CSV.read_bytes()


@pytest.mark.parametrize(
    ("status", "content", "error"),
    [
        (500, b"", urllib.error.HTTPError),
        (200, b"<html>maintenance</html>", zipfile.BadZipFile),
        (200, _zip(b"tampered"), ChecksumMismatch),
    ],
)
def test_a_bad_download_keeps_the_existing_file(serve, tmp_path, status, content, error):
    out = tmp_path / "raw.csv"
    out.write_text("good")
    with pytest.raises(error):
        download(out, serve(status, content))
    assert out.read_text() == "good"

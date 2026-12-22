"""Download the UCI Seoul Bike Sharing Demand dataset into data/raw/.

    python -m bikeops.ingestion.download

Source: UCI Machine Learning Repository, dataset 560 (CC BY 4.0).
https://archive.ics.uci.edu/dataset/560/seoul+bike+sharing+demand

The checksum pins the exact file, so a silent upstream change is caught instead of
quietly changing every downstream result.
"""

import hashlib
import io
import ssl
import sys
import urllib.request
import zipfile
from pathlib import Path

import certifi

URL = "https://archive.ics.uci.edu/static/public/560/seoul+bike+sharing+demand.zip"
MEMBER = "SeoulBikeData.csv"
SHA256 = "373339b71a8935d69e9af0abf26a70744632119862eeb3919efb389a7b749c60"
DEFAULT_OUT = Path(__file__).resolve().parents[3] / "data" / "raw" / "seoul_bike_data.csv"


class ChecksumMismatch(RuntimeError):
    pass


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def extract_csv(zip_bytes: bytes, expected_sha256: str = SHA256) -> bytes:
    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as z:
        data = z.read(MEMBER)
    digest = sha256(data)
    if digest != expected_sha256:
        raise ChecksumMismatch(f"{MEMBER}: expected sha256 {expected_sha256}, got {digest}")
    return data


def download(out: Path = DEFAULT_OUT, url: str = URL) -> Path:
    # certifi's CA bundle: python.org builds on macOS ship without root certificates
    ctx = ssl.create_default_context(cafile=certifi.where())
    with urllib.request.urlopen(url, timeout=60, context=ctx) as resp:
        data = extract_csv(resp.read())
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(data)
    return out


if __name__ == "__main__":
    path = download(Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_OUT)
    print(f"saved {path}")

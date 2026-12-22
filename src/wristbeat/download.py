"""Download the PPG-DaLiA archive from its official source."""

import hashlib
import sys
import urllib.request
import zipfile
from pathlib import Path

URL = "https://archive.ics.uci.edu/static/public/495/ppg+dalia.zip"
CHUNK = 1 << 20


def sha256(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def download(dest: Path, url: str = URL, expected_sha256: str | None = None) -> Path:
    """Fetch url to dest, unless dest is already there with the right hash.

    The server does not send a file size, so the file keeps a .part name until its hash
    matches. An interrupted download can therefore never be mistaken for a complete one.
    """
    if dest.exists():
        _check_hash(dest, expected_sha256)
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    with urllib.request.urlopen(url, timeout=60) as response, part.open("wb") as out:
        done = 0
        while chunk := response.read(CHUNK):
            out.write(chunk)
            done += len(chunk)
            if sys.stderr.isatty():
                print(f"\r{done / 1e9:.2f} GB", end="", file=sys.stderr)
    if sys.stderr.isatty():
        print(file=sys.stderr)
    _check_hash(part, expected_sha256)
    if not zipfile.is_zipfile(part):
        raise ValueError(f"{part} is not a complete zip file")
    return part.rename(dest)


def _check_hash(path: Path, expected: str | None) -> None:
    if expected and (actual := sha256(path)) != expected:
        raise ValueError(
            f"{path} has SHA-256 {actual}, expected {expected}. The download may be "
            "incomplete or the archive may have changed. Delete the file and try again."
        )

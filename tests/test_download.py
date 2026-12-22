import zipfile

import pytest

from wristbeat.download import download, sha256


@pytest.fixture
def source(tmp_path):
    path = tmp_path / "source.zip"
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("a.txt", "hello")
    return path


def test_download_saves_verified_file(source, tmp_path):
    dest = tmp_path / "out" / "data.zip"
    download(dest, source.as_uri(), sha256(source))
    assert dest.read_bytes() == source.read_bytes()
    assert not dest.with_name("data.zip.part").exists()


def test_truncated_download_is_rejected(source, tmp_path):
    expected = sha256(source)
    source.write_bytes(source.read_bytes()[:-10])
    dest = tmp_path / "data.zip"
    with pytest.raises(ValueError, match="incomplete"):
        download(dest, source.as_uri(), expected)
    assert not dest.exists()


def test_existing_file_with_wrong_hash_is_rejected(source, tmp_path):
    dest = tmp_path / "data.zip"
    dest.write_bytes(b"something else")
    with pytest.raises(ValueError, match="SHA-256"):
        download(dest, source.as_uri(), sha256(source))
    assert dest.read_bytes() == b"something else"

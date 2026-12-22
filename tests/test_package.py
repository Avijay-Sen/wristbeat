import tomllib
from pathlib import Path

import wristbeat


def test_installed_version_matches_pyproject():
    pyproject = Path(__file__).parents[1] / "pyproject.toml"
    declared = tomllib.loads(pyproject.read_text(encoding="utf-8"))["project"]["version"]
    assert wristbeat.__version__ == declared

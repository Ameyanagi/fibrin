from __future__ import annotations

import importlib
import sys
import zipfile
from pathlib import Path

import pytest

from fibrin.distribution import wheel
from fibrin.project import Project
from fibrin.toolchain import Target

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def core_wheel(tmp_path_factory):
    project = Project.load(ROOT / "tests/fixtures/core")
    return wheel(project, Target.detect(), tmp_path_factory.mktemp("core"), release=False)


@pytest.fixture(scope="session")
def core(core_wheel):
    tree = core_wheel.parent / "python"
    with zipfile.ZipFile(core_wheel) as archive:
        archive.extractall(tree)
    sys.path.insert(0, str(tree))
    try:
        yield importlib.import_module("fibrin_probe")
    finally:
        sys.path.remove(str(tree))
        sys.modules.pop("fibrin_probe", None)

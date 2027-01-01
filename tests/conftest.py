from __future__ import annotations

import importlib
import sys
import zipfile
from dataclasses import replace
from pathlib import Path

import pytest

from fibrin.distribution import wheel
from fibrin.project import Project
from fibrin.toolchain import Target

ROOT = Path(__file__).resolve().parents[1]


_ABIS = [None, "3.15t"] if sys.version_info >= (3, 15) else [None]


@pytest.fixture(scope="session", params=_ABIS)
def core_wheel(tmp_path_factory, request):
    project = Project.load(ROOT / "tests/fixtures/core")
    project = replace(project, abi3=request.param)
    return wheel(project, Target.detect(), tmp_path_factory.mktemp("core"), release=False)


@pytest.fixture(scope="session")
def core(core_wheel):
    tree = core_wheel.parent / "python"
    with zipfile.ZipFile(core_wheel) as archive:
        archive.extractall(tree)
    sys.path.insert(0, str(tree))
    try:
        module = importlib.import_module("fibrin_probe")
        assert Path(module.__file__).parent == tree
        yield module
    finally:
        sys.path.remove(str(tree))
        sys.modules.pop("fibrin_probe", None)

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
    yield from installed(core_wheel, "fibrin_probe")


@pytest.fixture(scope="session", params=_ABIS)
def arrays(tmp_path_factory, request):
    project = Project.load(ROOT / "tests/fixtures/arrays")
    project = replace(project, abi3=request.param)
    archive = wheel(project, Target.detect(), tmp_path_factory.mktemp("arrays"), release=False)
    yield from installed(archive, "fibrin_arrays")


@pytest.fixture(scope="session", params=_ABIS)
def rich(tmp_path_factory, request):
    project = Project.load(ROOT / "tests/fixtures/errors")
    project = replace(project, abi3=request.param)
    archive = wheel(project, Target.detect(), tmp_path_factory.mktemp("errors"), release=False)
    yield from installed(archive, "fibrin_errors")


def installed(path: Path, name: str):
    tree = path.parent / "python"
    with zipfile.ZipFile(path) as archive:
        archive.extractall(tree)
    sys.path.insert(0, str(tree))
    try:
        module = importlib.import_module(name)
        assert Path(module.__file__).parent == tree
        yield module
    finally:
        sys.path.remove(str(tree))
        sys.modules.pop(name, None)

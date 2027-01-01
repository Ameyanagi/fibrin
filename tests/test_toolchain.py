from dataclasses import replace

import pytest

from fibrin.distribution import metadata_files
from fibrin.errors import FibrinError
from fibrin.project import Project
from fibrin.toolchain import Target


@pytest.fixture(scope="module")
def target():
    current = Target.detect()
    return replace(
        current,
        version=[3, 15, 1],
        config={**current.config, "Py_GIL_DISABLED": 0},
    )


@pytest.mark.parametrize("minor", range(11, 16))
def test_stable_abi_floor(target, tmp_path, minor):
    floor = f"3.{minor}"
    assert target.suffix(floor) == ".abi3.so"
    assert target.tag(floor).startswith(f"cp3{minor}-abi3-")
    flags = target.extension_flags(floor, "probe", tmp_path, False)
    assert f"-DPy_LIMITED_API=0x03{minor:02x}0000" in flags


def test_abi_defaults(target):
    assert target.tag(None).startswith("cp311-abi3-")
    assert target.tag(True) == target.tag(None)
    assert target.tag(False).startswith("cp315-cp315-")
    with pytest.raises(FibrinError, match="headers"):
        replace(target, version=[3, 11, 0]).tag("3.12")


def test_free_threaded_target(target):
    ft = replace(target, config={**target.config, "Py_GIL_DISABLED": 1})
    assert ft.tag(None).startswith("cp315-cp315t-")
    assert ft.tag(False) == ft.tag(None)
    for setting in (True, "3.12"):
        with pytest.raises(FibrinError, match="free-threaded"):
            ft.tag(setting)


@pytest.mark.parametrize("free_threaded", [0, 1])
def test_dual_abi(target, free_threaded, tmp_path):
    py = replace(target, config={**target.config, "Py_GIL_DISABLED": free_threaded})
    assert py.tag("3.15t").startswith("cp315-abi3.abi3t-")
    assert py.suffix("3.15t") == ".abi3t.so"
    flags = py.extension_flags("3.15t", "probe", tmp_path, False)
    assert "-DPy_LIMITED_API=0x030f0000" in flags
    assert "-DPy_TARGET_ABI3T=0x030f0000" in flags
    with pytest.raises(FibrinError, match="3.15"):
        replace(py, version=[3, 14, 0]).tag("3.15t")


def test_wheel_expands_compressed_abi_tags():
    from pathlib import Path

    project = Project.load(Path(__file__).parent / "fixtures/core")
    wheel = metadata_files(project, "cp315-abi3.abi3t-linux_x86_64")["WHEEL"].decode()
    tags = [line for line in wheel.splitlines() if line.startswith("Tag: ")]
    assert tags == ["Tag: cp315-abi3-linux_x86_64", "Tag: cp315-abi3t-linux_x86_64"]


@pytest.mark.parametrize("setting", ['"3.10"', '"latest"', "3.13", "1", "[]"])
def test_invalid_abi_config(tmp_path, setting):
    (tmp_path / "src").mkdir()
    (tmp_path / "src/probe.blood").write_text("pub fn probe() {}")
    (tmp_path / "pyproject.toml").write_text(
        f'[project]\nname = "probe"\nversion = "1"\n[tool.fibrin]\nabi3 = {setting}\n'
    )
    with pytest.raises(FibrinError, match="abi3"):
        Project.load(tmp_path)

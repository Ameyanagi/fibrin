"""Windows ABI and staging checks that also run on POSIX development hosts."""

import sys
from dataclasses import replace
from pathlib import Path

import pytest

from fibrin.compiler import build_dir
from fibrin.errors import FibrinError
from fibrin.manifest import _fields, windows_link
from fibrin.portability import linux_policy
from fibrin.project import Project
from fibrin.toolchain import Target
from fibrin.windows import _exports, _header, import_library


def test_windows_tags_and_import_libraries(tmp_path):
    target = Target.detect()
    target = replace(
        target,
        platform="win32",
        wheel_platform="win-amd64",
        machine="AMD64",
        version=[3, 13, 1],
        prefix=str(tmp_path),
        base_prefix=str(tmp_path),
        config={**target.config, "Py_GIL_DISABLED": 0, "EXT_SUFFIX": ".cp313-win_amd64.pyd"},
    )
    assert target.tag(None) == "cp311-abi3-win_amd64"
    assert target.suffix(None) == ".pyd"
    assert target.tag(False) == "cp313-cp313-win_amd64"
    assert target.suffix(False) == ".cp313-win_amd64.pyd"
    assert linux_policy("pypi", target) is None
    flags = target.extension_flags(None, "example", tmp_path, False)
    assert "-DPy_LIMITED_API=0x030b0000" in flags
    assert all(not f.startswith("-Wl,") for f in flags)
    with pytest.raises(FibrinError, match="python3.lib"):
        import_library(target, None)
    libs = tmp_path / "libs"
    libs.mkdir()
    for name in ("python3.lib", "python313.lib", "python313t.lib"):
        (libs / name).touch()
    assert import_library(target, None) == libs / "python3.lib"
    assert import_library(target, False) == libs / "python313.lib"
    free = replace(target, config={**target.config, "Py_GIL_DISABLED": 1})
    assert import_library(free, None) == libs / "python313t.lib"
    assert "-DPy_GIL_DISABLED=1" in free.extension_flags(None, "example", tmp_path, False)


@pytest.mark.parametrize("extra", ["", 'windows: Link { libs: [], c_sources: ["user.c",] }'])
def test_windows_preserves_existing_manifest(tmp_path, extra):
    original = (
        """Package {
    name: "test"
    ffi: Ffi { symbols: ["fb_*"]
        // windows: Link { libs: ["hidden"] }
        common: Link { libs: ["keep"] }
        """
        + extra
        + """
        linux: Link { libs: ["pthread"] }
    }
}"""
    )
    additions = {
        "libs": ["python3"],
        "c_sources": ["bridge.c"],
        "include_dirs": ["sdk"],
        "lib_dirs": ["libs"],
    }
    updated = windows_link(original, additions)
    assert 'common: Link { libs: ["keep"] }' in updated
    assert 'linux: Link { libs: ["pthread"] }' in updated
    fields = {
        f.key: f.values
        for f in _fields(tmp_path / "package.blood", updated, tuple(additions))
        if f.section == "windows"
    }
    assert fields["libs"] == ("python3",)
    assert fields["c_sources"] == (("bridge.c", "user.c") if extra else ("bridge.c",))
    assert fields["include_dirs"] == ("sdk",)
    assert fields["lib_dirs"] == ("libs",)


@pytest.mark.skipif(
    sys.platform == "win32", reason="Compares against an independent POSIX static library"
)
def test_windows_header_matches_real_array_exports():
    project = Project.load(Path(__file__).parent / "fixtures" / "arrays")
    with build_dir(project, release=False, offline=True) as build:
        spec = build.generate()
        header = _header(build)
        build.archive()
        exported = _exports(header)
        assert len(exported) >= len(spec.functions)
        assert exported == _exports(build.work / "fibrin_api.h")
        assert any("py_Complex" in line for line in exported)

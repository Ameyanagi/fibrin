"""Build user packages from the exact inputs shipped to a downstream builder."""

import subprocess
import sys
import tarfile
import zipfile
from pathlib import Path

import pytest

from fibrin.cli import main
from fibrin.compiler import build_dir
from fibrin.distribution import sdist, wheel
from fibrin.errors import FibrinError
from fibrin.manifest import Layout
from fibrin.project import Project
from fibrin.toolchain import Target, cc_command


@pytest.fixture
def workspace(tmp_path):
    root = tmp_path / "project"
    sources = {
        "pyproject.toml": """\
[project]
name = "caller"
version = "0.1.0"
[tool.fibrin]
manifest-path = "native/package.blood"
""",
        "workspace.blood": """\
Workspace { members: ["native", "libs/*"], toolchain: "0.0.30" }
""",
        "package.lock": "Lock { deps: [] }\n",
        "libs/sums/package.blood": 'Package { name: "sums", version: "0.1.0", caps: [] }\n',
        "libs/sums/src/sums.blood": """\
namespace sums
pub fn plus_one(x: i64) -> i64 { x + 1 }
""",
        "native/package.blood": """\
Package {
    name: "caller"
    version: "0.1.0"
    // src: "../wrong"
    src: "code"
    caps: [.Fs]
    deps: [Dep { name: "sums", source: .Path { path: "../libs/sums" } }]
    ffi: Ffi {
        symbols: ["fb_*", "c_plus"]
        common: Link {
            c_sources: ["plus.c"]
            include_dirs: ["include"]
        }
    }
}
""",
        "native/include/plus.h": "#define PLUS 2\n",
        "native/plus.c": """\
#include <stdint.h>
#include "plus.h"
int64_t c_plus(int64_t n) { return n + PLUS; }
""",
        "native/code/caller.blood": """\
namespace caller

priv extern service Plus {
    fn inc(v: i64) -> i64 = "c_plus"
}

pub fn increment(x: i64) -> i64 { sums.plus_one(x) }

/// @py(nogil)
pub fn plus(x: i64) -> i64 needs { Plus } { Plus.inc(x) }

/// @py(nogil, error="OSError")
pub fn count(path: str) -> u64 needs { std.sys.Fs } fails { std.sys.IoError, std.Malformed } {
    std.sys.Fs.read_text(path)?.len()
}

pub fn read(path: str) -> py.Object needs { py.Python, std.sys.Fs } fails { py.Error } {
    let s = std.sys.Fs.read_text(path) catch { _ => fail py.os_error("cannot read") }
    py.string(s)?
}
""",
        "native/private/unrelated.h": "#error not a build input\n",
        "libs/unused/src/no_manifest.blood": "not a member\n",
        "other/package.blood": 'Package { name: "unrelated" }\n',
    }
    for name, text in sources.items():
        file = root / name
        file.parent.mkdir(exist_ok=True, parents=True)
        file.write_text(text)
    return root


def test_workspace_round_trip(workspace, tmp_path):
    # The implementation fragment is included by plus.c and must not be
    # separately compiled. The selected data file is an opaque build input.
    config = workspace / "pyproject.toml"
    config.write_text(
        config.read_text() + 'native-inputs = ["native/detail/*.c", "native/detail/table.bin"]\n'
    )
    detail = workspace / "native/detail"
    detail.mkdir()
    (detail / "bonus.c").write_text("int amount(void) { return PLUS; }\n")
    (detail / "table.bin").write_bytes(bytes(range(256)))
    source_c = workspace / "native/plus.c"
    source_c.write_text(
        source_c.read_text()
        .replace("int64_t c_plus", '#include "detail/bonus.c"\nint64_t c_plus')
        .replace("n + PLUS", "n + amount()")
    )
    project = Project.load(workspace)
    assert project.source == workspace / "native/code"
    original = {p.relative_to(workspace) for p in workspace.rglob("*") if p.is_file()}
    source = sdist(project, tmp_path)
    with tarfile.open(source) as archive:
        expected = original - {
            Path("native/private/unrelated.h"),
            Path("libs/unused/src/no_manifest.blood"),
            Path("other/package.blood"),
        }
        assert {Path(n).relative_to(project.basename) for n in archive.getnames()} == expected | {
            Path("PKG-INFO")
        }
        for entry in archive:
            assert entry.isfile()
            file = tmp_path / entry.name
            file.parent.mkdir(parents=True, exist_ok=True)
            file.write_bytes(archive.extractfile(entry).read())

    loaded = Project.load(tmp_path / project.basename)
    built = wheel(loaded, Target.detect(), tmp_path, release=False, offline=True)
    tree = tmp_path / "installed"
    with zipfile.ZipFile(built) as archive:
        archive.extractall(tree)
    (tree / "hello").write_text("hello from Blood")
    subprocess.run(
        [
            sys.executable,
            "-I",
            "-c",
            """\
import sys
sys.path.insert(0, sys.argv[1])
import caller
assert caller.increment(41) == 42
assert caller.plus(40) == 42
assert caller.count("hello") == 16
assert caller.read("hello") == "hello from Blood"
for function in (caller.count, caller.read):
    try:
        function("missing")
    except OSError:
        pass
    else:
        raise AssertionError("missing file")
""",
            str(tree),
        ],
        cwd=tree,
        check=True,
    )
    assert {p.relative_to(workspace) for p in workspace.rglob("*") if p.is_file()} == original


def test_capabilities_are_checked_by_blood(workspace):
    manifest = workspace / "native/package.blood"
    manifest.write_text(manifest.read_text().replace("caps: [.Fs]", "caps: []"))
    with (
        build_dir(Project.load(workspace), offline=True) as build,
        pytest.raises(FibrinError, match="Fs"),
    ):
        build.generate()
        build.blood("check")


def test_dependency_non_extern_service_requires_a_provider(workspace):
    (workspace / "libs/sums/src/host.blood").write_text(
        "namespace sums\npub service Host { fn bonus(x: i64) -> i64 }\n"
    )
    (workspace / "native/code/render.blood").write_text(
        "namespace caller\n"
        "pub fn combined(x: i64) -> i64 needs { sums.Host } { sums.Host.bonus(x) }\n"
    )
    with (
        build_dir(Project.load(workspace), offline=True) as build,
        pytest.raises(FibrinError, match="unsupported services.*sums.Host"),
    ):
        build.generate()


def test_dependency_extern_services(workspace):
    package = workspace / "native/package.blood"
    package.write_text(
        package.read_text().replace('name: "sums",', 'name: "sums", allow_ffi: true,')
    )
    dep = workspace / "libs/sums"
    (dep / "package.blood").write_text(
        'Package { name: "sums", version: "0.1.0", caps: [], '
        'ffi: Ffi { symbols: ["c_bonus"], common: Link { c_sources: ["bonus.c"] } } }\n'
    )
    (dep / "bonus.c").write_text(
        "#include <stdint.h>\nint64_t c_bonus(int64_t value) { return value + 5; }\n"
    )
    (dep / "src/host.blood").write_text(
        'namespace sums\npub shareable extern service Host { fn bonus(x: i64) -> i64 = "c_bonus" }\n'
    )
    (workspace / "native/code/render.blood").write_text(
        """\
namespace caller
/// @py(nogil)
pub fn combined(x: i64) -> i64 needs { Plus, sums.Host } {
    sums.Host.bonus(Plus.inc(x))
}
"""
    )
    with build_dir(Project.load(workspace), offline=True, release=False) as build:
        out = build.compile(Target.detect())
        assert build.externs == {"caller.Plus", "sums.Host"}
        subprocess.run(
            [
                sys.executable,
                "-I",
                "-c",
                "import sys; sys.path.insert(0, sys.argv[1]); import caller; "
                "assert caller.combined(35) == 42",
                str(out.extension.parent),
            ],
            check=True,
        )


@pytest.mark.parametrize(
    "file", ["package.lock", "native/plus.c", "native/include/plus.h", "libs/sums/src/sums.blood"]
)
def test_workspace_cannot_ship_symlinks_outside_project(workspace, tmp_path, file):
    outside = tmp_path / "unrelated"
    outside.write_text("private")
    source = workspace / file
    source.unlink()
    source.symlink_to(outside)
    with pytest.raises(FibrinError, match="leaves the project"):
        sdist(Project.load(workspace), tmp_path)


def test_require_workspace_membership(workspace):
    manifest = workspace / "workspace.blood"
    manifest.write_text('Workspace { members: ["libs/**"] }')
    with pytest.raises(FibrinError, match="not a member"):
        Layout.resolve(Project.load(workspace))
    manifest.write_text('Workspace { members: ["../other"] }')
    with pytest.raises(FibrinError, match="project-relative"):
        Layout.resolve(Project.load(workspace))


def test_native_input_globs(workspace, tmp_path):
    config = workspace / "pyproject.toml"
    config.write_text(config.read_text() + 'native-inputs = ["native/data/*.bin"]\n')
    project = Project.load(workspace)
    with pytest.raises(FibrinError, match="matched no files"):
        Layout.resolve(project)
    outside = tmp_path / "private.bin"
    outside.write_bytes(b"private")
    directory = workspace / "native/data"
    directory.mkdir()
    (directory / "table.bin").symlink_to(outside)
    with pytest.raises(FibrinError, match="leaves the project"):
        Layout.resolve(project)
    config.write_text(config.read_text().replace("native/data/*.bin", "native/code/*"))
    with pytest.raises(FibrinError, match="matched Blood sources"):
        Layout.resolve(Project.load(workspace))


def test_final_link_uses_only_reachable_libraries(workspace, tmp_path):
    native = workspace / "native"
    package = native / "package.blood"
    package.write_text(
        package.read_text().replace(
            'include_dirs: ["include"]',
            'include_dirs: ["include"], lib_dirs: ["vendor"], libs: ["fibrinmath"]',
        )
    )
    (native / "plus.c").write_text(
        "#include <stdint.h>\n"
        "extern int adjustment(void);\n"
        "int64_t c_plus(int64_t n) { return n + adjustment(); }\n"
    )
    # The local archive needs a symbol from a system library declared by
    # the dependency. There is no header or library in the extension itself.
    (tmp_path / "math.c").write_text(
        "extern const char *zlibVersion(void);\n"
        "int adjustment(void) { return zlibVersion() ? 2 : 0; }\n"
    )
    vendor = native / "vendor"
    vendor.mkdir()
    library = vendor / "libfibrinmath.a"
    subprocess.run([*cc_command(), "-fPIC", "-c", "math.c"], cwd=tmp_path, check=True)
    subprocess.run(["ar", "rcs", library, "math.o"], cwd=tmp_path, check=True)
    other = vendor / "libunrelated.a"
    other.write_bytes(b"not a build input")
    sums = workspace / "libs/sums/package.blood"
    sums.write_text(
        'Package { name: "sums", version: "0.1.0", caps: [], '
        'ffi: Ffi { common: Link { libs: ["z"] } } }\n'
    )
    (workspace / "libs/unused/package.blood").write_text(
        'Package { name: "unused", caps: [], '
        'ffi: Ffi { common: Link { libs: ["not_a_real_library"] } } }\n'
    )
    (workspace / "libs/unused/src/no_manifest.blood").write_text(
        "namespace unused\npub fn other() {}\n"
    )
    project = Project.load(workspace)
    with tarfile.open(sdist(project, tmp_path)) as archive:
        names = {Path(n).name for n in archive.getnames()}
        assert library.name in names and other.name not in names
    with build_dir(project, offline=True, release=False) as build:
        artifact = build.compile(Target.detect())
        assert "-lfibrinmath" in build.link_args and "-lz" in build.link_args
        assert "-lnot_a_real_library" not in build.link_args
        assert (build.package / "package.blood").read_bytes() == package.read_bytes()
        subprocess.run(
            [
                sys.executable,
                "-I",
                "-c",
                "import sys; sys.path.insert(0, sys.argv[1]); import caller; assert caller.plus(40) == 42",
                str(artifact.extension.parent),
            ],
            check=True,
        )


def test_embed_and_run_project(workspace, tmp_path, monkeypatch, capfd):
    script = workspace / "native/code/program.blood"
    script.write_text(
        """\
namespace caller

pub fn run() -> i64 needs { py.Python, std.sys.Fs, Plus } fails { py.Error } {
    let argv = py.import_module("sys")?.getattr("argv")?
    let text = read(argv.at(1)?.as_str()?)?
    let answer = increment(plus(39))
    let _ = py.builtin("print")?.call([argv.at(0)?, text, py.int(answer)?])?
    17
}
"""
    )
    message = tmp_path / "message"
    message.write_text("The result is")
    monkeypatch.chdir(workspace)
    assert main(["run", "--offline", "--", str(message)]) == 17
    assert f"{script} The result is 42" in capfd.readouterr().out
    assert main(["embed", "pyproject.toml", "--offline"]) == 0
    exe = workspace / "dist/caller"
    run = subprocess.run([exe, message], capture_output=True, text=True, cwd=tmp_path)
    assert run.returncode == 17, run.stderr
    assert run.stdout == f"{script} The result is 42\n"
    (workspace / "python").mkdir()
    helper = workspace / "python/helper.py"
    helper.write_text("value = 42\n")
    for source in (script, helper, workspace / "pyproject.toml", workspace / "native/plus.c"):
        before = source.read_bytes()
        assert main(["embed", "-o", str(source)]) == 1
        assert "cannot replace" in capfd.readouterr().err
        assert source.read_bytes() == before
    assert main(["run", "--entry", "missing"]) == 1
    assert "caller.missing" in capfd.readouterr().err
    assert main(["run", "--entry", "count"]) == 1
    assert "must take no parameters" in capfd.readouterr().err


def test_workspace_toolchain_conflicts_are_reported(workspace):
    from fibrin.errors import FibrinError

    project = Project.load(workspace)
    assert project.toolchain_source == "workspace.blood"
    pin = workspace / "workspace.blood"
    pin.write_text(pin.read_text().replace("0.0.30", "0.0.28"))
    assert Project.load(workspace).toolchain == "0.0.28"
    config = workspace / "pyproject.toml"
    config.write_text(config.read_text() + 'toolchain = "0.0.30"\n')
    with pytest.raises(FibrinError, match="toolchain mismatch.*workspace.blood"):
        Project.load(workspace)

import os
import subprocess
import sys
import zipfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import pytest

from fibrin import cli, development
from fibrin.cli import main
from fibrin.compiler import Build, build_dir
from fibrin.project import Project
from fibrin.scaffold import create
from fibrin.toolchain import Target


@pytest.fixture
def sample(tmp_path, monkeypatch):
    monkeypatch.setenv("FIBRIN_CACHE_DIR", str(tmp_path / "cache"))
    for key in (
        "CFLAGS",
        "CPPFLAGS",
        "LDFLAGS",
        "CPATH",
        "C_INCLUDE_PATH",
        "LIBRARY_PATH",
        "FIBRIN_KEEP_BUILD",
    ):
        monkeypatch.delenv(key, raising=False)
    root = create(tmp_path / "sample")
    (root / "src/lib.blood").write_text("pub fn add(a: i64, b: i64) -> i64 { a + b }\n")
    return root


def test_reuse_and_invalidation(sample, tmp_path, monkeypatch):
    calls = []
    bridges = []
    original = Build.archive
    compile_bridge = development.compile_bridge

    def compile_once(*args):
        bridges.append(args[1])
        compile_bridge(*args)

    def archive(self):
        calls.append(self.store)
        original(self)

    monkeypatch.setattr(Build, "archive", archive)
    monkeypatch.setattr(development, "compile_bridge", compile_once)
    source = sample / "src/lib.blood"
    project = Project.load(sample)
    dest = tmp_path / "artifacts"
    args = ["build", str(sample), "--offline", "-o", str(dest)]
    assert main(args) == 0
    assert main(args) == 0
    assert len(calls) == 1 and calls[0].is_dir()
    ts = source.stat()
    source.write_text(source.read_text().replace("a + b", "a - b"))
    os.utime(source, ns=(ts.st_atime_ns, ts.st_mtime_ns))
    assert main(args) == 0
    assert len(calls) == 2 and calls[1] == calls[0]
    if sys.platform != "win32":
        assert len(bridges) == 1
    with zipfile.ZipFile(next(dest.glob("*.whl"))) as wheel:
        wheel.extractall(tmp_path / "unpacked")
    subprocess.run(
        [
            sys.executable,
            "-I",
            "-c",
            "import sys; sys.path.insert(0,sys.argv[1]); import sample; assert sample.add(9,2)==7",
            str(tmp_path / "unpacked"),
        ],
        check=True,
    )
    cached = development._project_dir(project)
    next(cached.rglob("interface.pyi")).write_text("broken")
    assert main(args) == 0
    assert len(calls) == 3
    assert main([*args, "--no-cache"]) == 0
    assert len(calls) == 4 and calls[-1] != calls[0]
    monkeypatch.setenv("CFLAGS", "-DEXTERNAL_BUILD=1")
    assert main(args) == 0
    assert len(calls) == 5
    with build_dir(project, incremental=True, release=True) as build:
        assert build.store.parent == build.work
        assert not build.work.is_relative_to(cached)
    assert main(["clean", str(sample)]) == 0
    assert not cached.exists()
    assert next(dest.glob("*.whl")).is_file()
    assert source.is_file()


def test_parallel_builds_share_only_completed_artifacts(sample, tmp_path):
    project = Project.load(sample)
    target = Target.detect()

    def compile_once(index):
        with build_dir(project, release=False, incremental=True) as build:
            result = build.compile(target)
            return result.extension.read_bytes(), result.spec is not None

    with ThreadPoolExecutor(max_workers=2) as pool:
        first, second = pool.map(compile_once, range(2))
    assert first[0] == second[0]
    assert first[1] != second[1]


def test_watch_rebuilds_after_bad_source_and_reinstalls_only_metadata(sample, monkeypatch, capfd):
    target = replace(Target.detect(), venv=True)
    monkeypatch.setattr(cli, "_target", lambda opts: target)
    installed = []

    def install(target, project, path, no_deps):
        installed.append(str(project.metadata.version))
        assert path.exists()
        return 0

    monkeypatch.setattr(cli, "_install", install)
    root = sample / ".fibrin/editable" / target.tag(None)
    original = sample / "src/lib.blood"
    extra = sample / "src/extra.blood"
    config = sample / "pyproject.toml"

    def steps():
        before = (root / "sample.pyi").read_bytes()
        extra.write_text("pub fn fail_now() -> i64 { 1 + }")
        yield
        yield
        assert (root / "sample.pyi").read_bytes() == before
        extra.write_text("pub fn extra() -> i64 { 42 }")
        yield
        yield
        assert "extra" in (root / "sample.pyi").read_text()
        extra.unlink()
        yield
        yield
        assert (root / "sample.pyi").read_bytes() == before
        assert original.exists()
        config.write_text(config.read_text().replace("0.1.0", "0.2.0"))
        yield
        yield
        raise KeyboardInterrupt

    edits = steps()
    monkeypatch.setattr(development.time, "sleep", lambda seconds: next(edits))
    assert main(["develop", str(sample), "--watch"]) == 130
    out, err = capfd.readouterr()
    assert "Waiting for edits." in err
    assert out.count("Ready.") == 4
    assert installed == ["0.1.0", "0.2.0"]
    assert main(["clean", str(sample)]) == 0
    assert (root / "sample.pyi").exists()


def test_install_failure_preserves_last_editable_tree(sample, monkeypatch):
    target = replace(Target.detect(), venv=True)
    monkeypatch.setattr(cli, "_target", lambda opts: target)
    root = sample / ".fibrin/editable" / target.tag(None)
    root.mkdir(parents=True)
    (root / "last_good").write_text("retained")
    monkeypatch.setattr(cli, "_install", lambda *args: 1)
    assert main(["develop", str(sample)]) == 1
    assert (root / "last_good").read_text() == "retained"

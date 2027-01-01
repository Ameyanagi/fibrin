import base64
import csv
import hashlib
import io
import os
import subprocess
import sys
import tarfile
import zipfile
from pathlib import Path

import pytest
from packaging.utils import parse_wheel_filename

from fibrin import backend
from fibrin.distribution import atomic_output, sdist, wheel
from fibrin.errors import FibrinError
from fibrin.project import Project
from fibrin.scaffold import create
from fibrin.toolchain import Target


@pytest.fixture
def mixed(tmp_path):
    base = create(tmp_path / "mixed-demo", mixed=True)
    config = base / "pyproject.toml"
    config.write_text(
        config.read_text().replace(
            "[tool.fibrin]",
            """license = "MIT"
license-files = ["COPYING.txt"]

[project.scripts]
demo-add = "mixed_demo:main"

[tool.fibrin]
include = ["tests", "docs/*.txt"]""",
        )
    )
    (base / "COPYING.txt").write_text("fixture only")
    (base / "docs").mkdir()
    (base / "docs/example.txt").write_text("source only")
    (base / "docs/private.md").write_text("not selected")
    (base / ".env").write_text("ignored")
    (base / "python/mixed_demo/util.py").write_text("offset = 2\n")
    (base / "python/mixed_demo/extra.csv").write_text("a,b\n1,2\n")
    (base / "python/mixed_demo/old.so").write_bytes(b"old binary")
    for name in ("build", "dist", "venv"):
        package = base / "python/mixed_demo" / name
        package.mkdir()
        (package / "__init__.py").write_text(f"kind = {name!r}\n")
    (base / "src/build").mkdir()
    (base / "src/build/info.blood").write_text("pub fn info() -> i64 { 42 }\n")
    with (base / "python/mixed_demo/__init__.py").open("a") as stream:
        stream.write("def main():\n    return add(40, 2)\n")
    return Project.load(base)


def check_record(archive, dist):
    record = f"{dist}/RECORD"
    rows = list(csv.reader(io.StringIO(archive.read(record).decode())))
    assert len(rows) == len(archive.namelist())
    assert {r[0] for r in rows} == set(archive.namelist())
    assert rows[-1] == [record, "", ""]
    for name, digest, size in rows[:-1]:
        data = archive.read(name)
        assert int(size) == len(data)
        encoded = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=")
        assert digest == "sha256=" + encoded.decode()


def test_mixed_backend_preserves_prepared_metadata(mixed, monkeypatch, tmp_path):
    monkeypatch.delenv("SOURCE_DATE_EPOCH", raising=False)
    monkeypatch.chdir(mixed.root)
    dest, prepared = tmp_path / "dist", tmp_path / "prepared"
    options = {"release": "false", "offline": "true"}
    info = prepared / backend.prepare_metadata_for_build_wheel(prepared, options)
    (info / "build-details.json").write_text('{"source": "fixture"}')
    path = dest / backend.build_wheel(dest, options, info)
    with zipfile.ZipFile(path) as archive:
        check_record(archive, mixed.dist_info)
        for item in info.rglob("*"):
            if item.is_file():
                assert archive.read(item.relative_to(prepared).as_posix()) == item.read_bytes()
        names = archive.namelist()
        assert "mixed_demo/_native.pyi" in names
        assert "mixed_demo/py.typed" in names
        assert "mixed_demo/extra.csv" in names
        assert "mixed_demo/old.so" not in names
        assert f"{mixed.dist_info}/licenses/COPYING.txt" in names
        scripts = archive.read(f"{mixed.dist_info}/entry_points.txt")
        assert b"demo-add = mixed_demo:main" in scripts
        assert not any(p.startswith(("tests/", "docs/", "src/")) for p in names)
        assert all(i.date_time == (1980, 1, 1, 0, 0, 0) for i in archive.infolist())
        tree = tmp_path / "installed"
        archive.extractall(tree)
    code = f"""
import sys
sys.path.insert(0, {str(tree)!r})
from importlib.metadata import distribution
import mixed_demo
from mixed_demo import build, dist, venv
assert (build.kind, dist.kind, venv.kind) == ("build", "dist", "venv")
assert mixed_demo._native.info() == 42
assert mixed_demo.main() == 42
assert distribution("mixed-demo").version == '0.1.0'
assert mixed_demo._native.__name__ == 'mixed_demo._native'
"""
    subprocess.run([sys.executable, "-I", "-X", "dev", "-c", code], check=True)


def test_reproducible_source_package(mixed, tmp_path, monkeypatch):
    monkeypatch.setenv("SOURCE_DATE_EPOCH", "1234567890")
    first = sdist(mixed, tmp_path / "one")
    os.utime(mixed.sources[0], times=(101, 102))
    second = sdist(mixed, tmp_path / "two")
    assert first.read_bytes() == second.read_bytes()
    with tarfile.open(first, "r:gz") as package:
        prefix = mixed.basename + "/"
        assert all(m.mtime == 1234567890 and m.isfile() for m in package.getmembers())
        assert all(m.name.startswith(prefix) for m in package.getmembers())
        files = {m.name.removeprefix(prefix) for m in package.getmembers()}
        assert {
            "PKG-INFO",
            "pyproject.toml",
            "COPYING.txt",
            "README.md",
            "src/lib.blood",
            "src/build/info.blood",
            "python/mixed_demo/build/__init__.py",
            "python/mixed_demo/dist/__init__.py",
            "python/mixed_demo/venv/__init__.py",
            "python/mixed_demo/__init__.py",
            "python/mixed_demo/extra.csv",
            "tests/test_add.py",
            "docs/example.txt",
        }.issubset(files)
        assert not {".env", "docs/private.md", "python/mixed_demo/old.so"} & files


def test_editable_overlay_follows_source_replacement(mixed, tmp_path, monkeypatch):
    monkeypatch.chdir(mixed.root)
    dest = tmp_path / "dist"
    info = tmp_path / "metadata"
    backend.prepare_metadata_for_build_editable(info)
    filename = backend.build_editable(dest, metadata_directory=info)
    with zipfile.ZipFile(dest / filename) as archive:
        check_record(archive, mixed.dist_info)
        tree = Path(archive.read("mixed_demo.pth").decode().strip())
        assert tree.is_relative_to(mixed.root / ".fibrin")
    source = mixed.root / "python/mixed_demo/util.py"
    assert (tree / "mixed_demo/util.py").samefile(source)
    with atomic_output(source) as temp:
        temp.write_text("offset = 3\n")
    subprocess.run(
        [
            sys.executable,
            "-I",
            "-X",
            "dev",
            "-c",
            f"import sys; sys.path.insert(0, {str(tree)!r}); "
            "from mixed_demo import add, util; assert add(39, util.offset) == 42",
        ],
        check=True,
    )
    assert not list(mixed.python_source.rglob("*.pyi"))
    assert len(list(mixed.python_source.rglob("*.so"))) == 1  # Preexisting fixture.


@pytest.mark.parametrize("epoch", ["-1", "nan", "4294967296", "1" * 7000])
def test_invalid_epoch(mixed, tmp_path, monkeypatch, epoch):
    monkeypatch.setenv("SOURCE_DATE_EPOCH", epoch)
    with pytest.raises(FibrinError, match="SOURCE_DATE_EPOCH"):
        sdist(mixed, tmp_path)


def test_interrupted_write_keeps_original(tmp_path):
    dest = tmp_path / "out.whl"
    dest.write_bytes(b"original")
    with pytest.raises(RuntimeError), atomic_output(dest) as tmp:
        tmp.write_bytes(b"partial")
        raise RuntimeError("failed link")
    assert dest.read_bytes() == b"original"
    assert list(tmp_path.iterdir()) == [dest]


def test_explicit_stub_and_typed_marker_are_preserved(mixed, tmp_path):
    base = mixed.python_source / "mixed_demo"
    (base / "_native.pyi").write_text("def add(a: int, b: int) -> int: ...\n")
    (base / "py.typed").write_text("partial\n")
    archive = wheel(mixed, Target.detect(), tmp_path, release=False)
    name, version, _, tags = parse_wheel_filename(archive.name)
    assert name == "mixed-demo"
    assert str(version) == "0.1.0"
    with zipfile.ZipFile(archive) as z:
        assert z.read("mixed_demo/_native.pyi") == (base / "_native.pyi").read_bytes()
        assert z.read("mixed_demo/py.typed") == b"partial\n"
        wheel_info = z.read(f"{mixed.dist_info}/WHEEL").decode()
        assert all("Tag: " + str(tag) in wheel_info for tag in tags)

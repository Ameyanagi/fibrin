import sys
import zipfile
from dataclasses import replace

import pytest
from packaging.utils import parse_wheel_filename

from fibrin import backend, cli
from fibrin.compiler import Build
from fibrin.distribution import wheels
from fibrin.errors import FibrinError
from fibrin.portability import linux_policy
from fibrin.project import Project
from fibrin.scaffold import create
from fibrin.toolchain import Target


@pytest.fixture(scope="module")
def linux():
    return replace(Target.detect(), platform="linux", machine="x86_64")


def test_select_platform(linux):
    assert linux_policy("pypi", linux) == "auto"
    assert linux_policy("manylinux", linux) == "auto"
    assert linux_policy("native", linux) is None
    assert linux_policy("linux", linux) is None
    assert linux_policy("manylinux2014", linux) == "manylinux2014_x86_64"
    assert linux_policy("manylinux_2_34", linux) == "manylinux_2_34_x86_64"
    assert linux_policy("musllinux_1_2_x86_64", linux) == "musllinux_1_2_x86_64"
    with pytest.raises(FibrinError, match="incompatible"):
        linux_policy("manylinux_2_34_aarch64", linux)
    with pytest.raises(FibrinError, match="invalid"):
        linux_policy("linux_arm64", linux)
    mac = replace(linux, platform="darwin", machine="arm64")
    assert linux_policy("pypi", mac) is None
    with pytest.raises(FibrinError, match="Linux"):
        linux_policy("manylinux", mac)


@pytest.mark.skipif(sys.platform != "linux", reason="Linux wheel repair")
def test_build_portable_wheel(tmp_path, monkeypatch):
    monkeypatch.delenv("SOURCE_DATE_EPOCH", raising=False)
    monkeypatch.chdir(create(tmp_path / "portable_demo"))
    settings = {"compatibility": "manylinux", "release": "false"}
    assert any("auditwheel" in r for r in backend.get_requires_for_build_wheel(settings))
    assert backend.get_requires_for_build_wheel() == []
    assert backend.get_requires_for_build_editable(settings) == []
    dest = tmp_path / "wheels"
    metadata = tmp_path / "prepared"
    info = metadata / backend.prepare_metadata_for_build_wheel(metadata, settings)
    assert not (info / "WHEEL").exists()
    name = backend.build_wheel(dest, settings, info)
    assert [p.name for p in dest.iterdir()] == [name]
    _, _, _, tags = parse_wheel_filename(name)
    assert all(t.platform.startswith("manylinux") for t in tags)
    with zipfile.ZipFile(dest / name) as archive:
        assert archive.read(f"{info.name}/METADATA") == (info / "METADATA").read_bytes()
        metadata_text = archive.read(f"{info.name}/WHEEL").decode()
        assert all(f"Tag: {t}\n" in metadata_text for t in tags)
        assert "native" not in metadata_text
        assert all(item.date_time == (1980, 1, 1, 0, 0, 0) for item in archive.infolist())


def test_duplicate_interpreter_deduplication(tmp_path, monkeypatch):
    root = create(tmp_path / "native_demo")
    builds = 0
    archive = Build.archive

    def count_build(self):
        nonlocal builds
        builds += 1
        return archive(self)

    monkeypatch.setattr(Build, "archive", count_build)
    assert cli.main(["build", str(root), "-i", sys.executable, "-i", sys.executable]) == 0
    assert builds == 1
    assert len(list((root / "dist").glob("*.whl"))) == 1


def test_interpreter_constraints_checked_before_deduplication(tmp_path, linux):
    root = create(tmp_path / "capped")
    path = root / "pyproject.toml"
    path.write_text(path.read_text().replace(">=3.11", ">=3.11,<3.14"))
    project = Project.load(root)
    versions = [replace(linux, version=[3, minor, 1]) for minor in (11, 14)]
    with pytest.raises(FibrinError, match="selected 3.14.1"):
        wheels(project, versions, root / "dist")
    assert not (root / "dist").exists()


def test_refuse_foreign_architecture_before_compilation(tmp_path, monkeypatch):
    root = create(tmp_path / "bad_platform")
    target = Target.detect()
    arch = "aarch64" if target.machine == "x86_64" else "x86_64"
    monkeypatch.setattr(Build, "compile", lambda *_: pytest.fail("unexpected compilation"))
    policy = "manylinux_2_28_" + arch
    assert cli.main(["build", str(root), "--compatibility", policy]) == 1
    assert not (root / "dist").exists()


@pytest.mark.skipif(sys.platform != "linux", reason="Linux wheel repair")
def test_failed_audit_leaves_no_local_fallback(tmp_path, monkeypatch):
    root = create(tmp_path / "refused_demo")

    def refuse(*args, **kwargs):
        raise FibrinError("target policy too old")

    monkeypatch.setattr("fibrin.distribution.repair", refuse)
    assert cli.main(["build", str(root), "--compatibility", "manylinux_2_17"]) == 1
    assert not (root / "dist").exists()
    assert Project.load(root).compatibility == "native"

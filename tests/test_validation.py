import shutil
import zipfile
from dataclasses import replace

import pytest

from fibrin import validation
from fibrin.cli import main
from fibrin.distribution import _zip, metadata_files, wheel
from fibrin.errors import FibrinError
from fibrin.project import Project
from fibrin.scaffold import create
from fibrin.toolchain import Target
from fibrin.validation import validate_wheel


@pytest.fixture(scope="module")
def sample(tmp_path_factory):
    root = tmp_path_factory.mktemp("check-wheel")
    project = Project.load(create(root / "sample"))
    target = Target.detect()
    archive = wheel(project, target, root, release=False)
    return project, target, archive


def test_validate_final_artifact(sample):
    project, target, archive = sample
    validate_wheel(project, archive, [target])


def test_unexpected_exports_are_rejected(sample, tmp_path, monkeypatch):
    project, target, _ = sample
    monkeypatch.setattr(validation.shutil, "which", lambda name: name)
    monkeypatch.setattr(validation, "run", lambda *a, **kw: "PyInit_sample\nfb_export_0\n")
    with pytest.raises(FibrinError, match="unexpected exports"):
        validation._extension(project, replace(target, platform="linux"), tmp_path, False)


def test_wrong_macos_minimum_and_local_libraries(sample, tmp_path, monkeypatch):
    project, target, _ = sample
    mac = replace(target, platform="darwin", machine="arm64")
    project = replace(project, compatibility="pypi")
    outputs = {
        "-gUj": "_PyInit_sample\n",
        "-l": "cmd LC_BUILD_VERSION\n minos 15.1\n",
        "-L": "sample:\n\t/opt/homebrew/lib/libdemo.dylib (compatibility version 1.0)\n",
    }
    monkeypatch.setattr(validation.shutil, "which", lambda name: name)
    monkeypatch.setattr(validation, "run", lambda cmd, **kw: outputs[cmd[1]])
    with pytest.raises(FibrinError, match="deployment target"):
        validation._extension(project, mac, tmp_path, False)
    outputs["-l"] = "cmd LC_BUILD_VERSION\n minos 15.0\n"
    with pytest.raises(FibrinError, match="local library"):
        validation._extension(project, mac, tmp_path, False)
    outputs["-L"] = "sample:\n\t/usr/lib/libSystem.B.dylib\n\t@loader_path/.libs/libdemo.dylib\n"
    validation._extension(project, mac, tmp_path, False)


def test_windows_allows_native_blood_exports_and_one_python_initializer(
    sample, tmp_path, monkeypatch
):
    project, target, _ = sample
    win = replace(target, platform="win32")
    exports = ["PyInit_sample", "fb_export_0", "blood_thread_enter"]
    monkeypatch.setattr(validation.shutil, "which", lambda name: name)
    monkeypatch.setattr(
        validation, "run", lambda *a, **kw: "".join(f"  Name: {s}\n" for s in exports)
    )
    validation._extension(project, win, tmp_path, False)
    exports.append("PyInit_other")
    with pytest.raises(FibrinError, match="unexpected Python exports"):
        validation._extension(project, win, tmp_path, False)


def test_wrong_bytes_or_unsafe_paths_are_rejected(sample, tmp_path):
    project, target, archive = sample
    path = tmp_path / archive.name
    with zipfile.ZipFile(archive) as src, zipfile.ZipFile(path, "w") as dst:
        for name in src.namelist():
            dst.writestr(name, b"damaged" if name.endswith(".pyi") else src.read(name))
    with pytest.raises(FibrinError, match="RECORD hash or size"):
        validate_wheel(project, path, [target])
    with zipfile.ZipFile(path, "a") as dst:
        dst.writestr("../unexpected.py", "raise RuntimeError()")
    with pytest.raises(FibrinError, match="unsafe"):
        validate_wheel(project, path, [target])
    assert not (tmp_path / "unexpected.py").exists()


def test_duplicate_entries(sample, tmp_path):
    project, target, archive = sample
    path = tmp_path / archive.name
    shutil.copyfile(archive, path)
    with pytest.warns(UserWarning, match="Duplicate"), zipfile.ZipFile(path, "a") as dst:
        dst.writestr("sample.pyi", "def bad(): ...")
    with pytest.raises(FibrinError, match="duplicate wheel entry"):
        validate_wheel(project, path, [target])


def test_bad_metadata_or_missing_implementation(sample, tmp_path):
    project, target, archive = sample
    path = tmp_path / archive.name
    tag = target.tag(project.abi3)
    metadata = metadata_files(project, tag)
    _zip(path, project, {"sample.pyi": b""}, metadata)
    with pytest.raises(FibrinError, match="wheel is missing sample"):
        validate_wheel(project, path, [target])
    bad = metadata_files(project, "py3-none-any")
    _zip(path, project, {}, bad)
    with pytest.raises(FibrinError, match="WHEEL metadata"):
        validate_wheel(project, path, [target])
    metadata["METADATA"] = metadata["METADATA"].replace(b"Name: sample", b"Name: other")
    _zip(path, project, {}, metadata)
    with pytest.raises(FibrinError, match="METADATA"):
        validate_wheel(project, path, [target])


def test_stable_audit_cannot_silently_disappear(sample, monkeypatch):
    project, target, archive = sample
    if not target.abi3_minor(project.abi3):
        pytest.skip("this target does not use the stable ABI")
    monkeypatch.setattr(validation.shutil, "which", lambda _: None)
    with pytest.raises(FibrinError, match="abi3audit"):
        validate_wheel(project, archive, [target])


def test_validation_failure_keeps_last_distribution(sample, tmp_path, monkeypatch, capfd):
    project, _, archive = sample
    old = tmp_path / archive.name
    old.write_bytes(b"last known good")

    def broken(*args, **kw):
        raise FibrinError("bad binary")

    monkeypatch.setattr(validation, "validate_wheel", broken)
    assert main(["build", str(project.root), "--validate", "-o", str(tmp_path)]) == 1
    assert "bad binary" in capfd.readouterr().err
    assert old.read_bytes() == b"last known good"


def test_publish_dry_run_validates_and_never_uploads(tmp_path, monkeypatch, capfd):
    project = create(tmp_path / "prepare_release")
    checked = []
    actual = validation.validate_wheel

    def check(p, path, targets, **kwargs):
        checked.append(path.name)
        actual(p, path, targets, **kwargs)

    monkeypatch.setattr(validation, "validate_wheel", check)
    assert main(["publish", str(project), "--dry-run", "--offline"]) == 0
    assert "No files uploaded" in capfd.readouterr().out
    assert checked == [next((project / "dist").glob("*.whl")).name]
    assert next((project / "dist").glob("*.tar.gz")).is_file()

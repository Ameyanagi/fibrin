from pathlib import Path

import pytest

from fibrin.cli import main
from fibrin.scaffold import create


def test_verify_both_engines_and_the_built_wheel(tmp_path, capfd):
    root = create(tmp_path / "native_sum")
    # A stale module in the checkout must not shadow the wheel.
    (root / "native_sum.py").write_text("raise RuntimeError('stale')\n")
    assert (
        main(["verify", str(root), "--engine", "both", "--seeds", "4:3", "--runner", "unittest"])
        == 0
    )
    out, err = capfd.readouterr()
    assert "Checked native_sum" in out
    assert out.count("pass cases=3") == 2
    assert "Blood (native)" in out and "Blood (vm)" in out
    assert "Ran 2 tests" in err


def test_blood_failure_prevents_python_execution(tmp_path, capfd):
    root = create(tmp_path / "failing")
    (root / "src/fail_tests.blood").write_text(
        'test "bad sum" (seed: u64) { assert add(1, 2) == 4 }\n'
    )
    (root / "tests/test_add.py").write_text("raise RuntimeError('Python stage ran')\n")
    assert main(["verify", str(root), "--seed", "19", "-k", "bad sum"]) == 1
    out, err = capfd.readouterr()
    assert "bad sum" in err
    assert "19" in err
    assert "Python stage ran" not in out + err


@pytest.mark.parametrize("runner", ["pytest", "unittest"])
@pytest.mark.parametrize("layout", ["root", "package"])
def test_runner_uses_fresh_wheel(tmp_path, capfd, runner, layout):
    root = create(tmp_path / "current_build")
    (root / "current_build.py").write_text("raise RuntimeError('stale checkout')\n")
    if layout == "root":
        (root / "tests/test_add.py").rename(root / "test_add.py")
        (root / "tests").rmdir()
    else:
        (root / "tests/__init__.py").touch()
    assert main(["test", str(root), "--runner", runner]) == 0
    out, err = capfd.readouterr()
    assert "2 passed" in out if runner == "pytest" else "Ran 2 tests" in err


def test_staged_package_contains_only_its_own_tests(tmp_path, capfd):
    root = create(tmp_path / "no_native_tests")
    (root / "src/lib.blood").write_text("pub fn add(a: i64, b: i64) -> i64 { a + b }\n")
    assert main(["verify", str(root), "--", "-q"]) == 0
    out, _ = capfd.readouterr()
    assert "No Blood tests found" in out
    assert "2 passed" in out
    assert main(["verify", str(root), "--blood-only"]) == 1
    assert "no matching tests" in capfd.readouterr().err


def test_blood_only_accepts_filters_and_rejects_python_options(tmp_path, capfd):
    root = create(tmp_path / "filtered")
    assert main(["verify", str(root), "--blood-only", "-k", "opposites", "--engine", "vm"]) == 0
    assert "passed=1" in capfd.readouterr().out
    assert main(["verify", str(root), "--blood-only", "--", "-q"]) == 1
    assert "Python test options" in capfd.readouterr().err
    assert main(["verify", str(root), "--replay", "case", "-k", "sum"]) == 1
    assert "--replay" in capfd.readouterr().err


def test_import_smoke_when_no_python_suite(tmp_path, capfd):
    root = create(tmp_path / "only_blood")
    (root / "tests/test_add.py").unlink()
    (root / "tests").rmdir()
    assert main(["verify", str(root), "--offline"]) == 0
    out, _ = capfd.readouterr()
    assert "Checking import of only_blood" in out


def test_configured_testpaths_are_not_an_import_only_check(tmp_path, capfd):
    root = create(tmp_path / "custom_checks")
    (root / "tests").rename(root / "checks")
    (root / "checks/test_add.py").write_text("def test_failed():\n    assert False\n")
    config = root / "pyproject.toml"
    config.write_text(config.read_text() + '\n[tool.pytest.ini_options]\ntestpaths = ["checks"]\n')
    assert main(["verify", str(root), "--offline"]) == 1
    assert "test_failed" in capfd.readouterr().out


@pytest.mark.parametrize("engine", ["native", "vm"])
def test_array_properties_when_verify_is_cached(engine, capfd):
    import json
    import subprocess

    root = Path(__file__).parents[1] / "examples/arrays"
    info = subprocess.run(
        ["blood", "--json", "pkg", "info", "verify"],
        cwd=root,
        capture_output=True,
        text=True,
    )
    if info.returncode or not json.loads(info.stdout).get("cached"):
        pytest.skip("Blood verify package is not cached")
    assert (
        main(["verify", str(root), "--offline", "--engine", engine, "--blood-only", "--seed", "23"])
        == 0
    )
    out, _ = capfd.readouterr()
    assert "passed=2" in out and "squared length" in out


def test_auto_runner_never_discards_pytest_functions(tmp_path, capfd):
    import os
    import venv

    root = create(tmp_path / "mixed_tests")
    clean = tmp_path / "clean"
    venv.create(clean, with_pip=False)
    exe = clean / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    command = ["verify", str(root), "--offline", "-i", str(exe)]
    assert main(command) == 0
    assert "Ran 2 tests" in capfd.readouterr().err
    (root / "tests/test_extra.py").write_text("def test_broken():\n    assert False\n")
    assert main(command) == 1
    assert "pytest is required for tests/test_extra.py" in capfd.readouterr().err
    (root / "tests/test_add.py").unlink()
    assert main([*command, "--runner", "unittest"]) != 0
    assert "no tests" in capfd.readouterr().err.lower()


def test_discovery_suspicious_files(tmp_path):
    from fibrin.testing import pytest_evidence, python_tests

    root = create(tmp_path / "suite")
    assert pytest_evidence(root, python_tests(root)) is None
    for name, source in [
        ("acme_test.py", "pass"),
        ("test_demo.py", "class TestIgnored:\n    def test_it(self): pass"),
        ("test_base.py", "class TestOther(object):\n    def test_it(self): pass"),
        ("test_extra.py", "async def test_async(): pass"),
        ("test_pytest.py", "import pytest"),
        ("conftest.py", ""),
    ]:
        path = root / "tests" / name
        path.write_text(source)
        assert name in pytest_evidence(root, python_tests(root))
        path.unlink()
    (root / "tests/test_cases.py").write_text(
        "from unittest import TestCase as Case\n"
        "class Parent(Case): pass\n"
        "class TestNormal(Parent):\n    def test_method(self): pass\n"
    )
    assert pytest_evidence(root, python_tests(root)) is None
    for filename, header in (("tox.ini", "pytest"), ("setup.cfg", "tool:pytest")):
        config = root / filename
        config.write_text(f"[{header}]\ntestpaths = checks\n")
        assert pytest_evidence(root, []) == filename
        config.unlink()


@pytest.mark.parametrize("namespace", ["", "namespace mapped\n"])
def test_author_source_locations(tmp_path, namespace, capfd):
    root = create(tmp_path / "mapped")
    (root / "src/lib.blood").write_text(namespace + "pub fn bad() -> i64 { not_a_value }\n")
    assert main(["check", str(root)]) == 1
    line = 2 if namespace else 1
    err = capfd.readouterr().err
    assert "src/user/" not in err and f"src/lib.blood:{line}:" in err
    assert f"{line} | pub fn bad()" in err
    (root / "src/lib.blood").write_text("/// @py(borow)\npub fn bad() -> i64 { 1 }\n")
    assert main(["check", str(root)]) == 1
    err = capfd.readouterr().err
    assert "src/lib.blood:2" in err and "mapped.bad" in err


def test_scaffold_and_project_doctor(tmp_path, capfd, monkeypatch):
    import json
    import tomllib

    from fibrin import __version__
    from fibrin.project import TOOLCHAIN
    from fibrin.toolchain import Target

    root = create(tmp_path / "inspect_me")
    config = root / "pyproject.toml"
    data = tomllib.loads(config.read_text())
    assert data["tool"]["fibrin"]["toolchain"] == TOOLCHAIN
    pin = data["build-system"]["requires"][0]
    assert "@main" not in pin and (pin == f"fibrin=={__version__}" or ".git@" in pin)
    config.write_text(config.read_text() + "abi3 = false\n")
    monkeypatch.chdir(root)
    assert main(["doctor", "--json", "--probe"]) == 0
    report = json.loads(capfd.readouterr().out)
    assert report["project"] == str(root)
    assert report["blood"]["source"] == "pyproject.toml"
    assert report["wheel"]["tag"] == Target.detect().tag(False)
    assert report["probe"].endswith(report["wheel"]["tag"] + ".whl")
    monkeypatch.setenv("BLOOD_TOOLCHAIN", "0.0.5")
    assert main(["doctor", "--json"]) == 1
    assert "BLOOD_TOOLCHAIN" in json.loads(capfd.readouterr().out)["error"]

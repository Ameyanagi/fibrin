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

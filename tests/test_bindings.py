"""Differential verification against real, independently built adapters."""

import re
import shutil
import sys
import venv
from pathlib import Path

import pytest

from fibrin.cli import main
from fibrin.compiler import Build
from fibrin.errors import FibrinError
from fibrin.scaffold import create
from fibrin.verification import cases
from fibrin.verification.process import Worker

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture(scope="module")
def errors(tmp_path_factory):
    # The oracle must also work without the external verify test dependency.
    root = tmp_path_factory.mktemp("offline") / "errors"
    shutil.copytree(
        FIXTURES / "errors", root, ignore=shutil.ignore_patterns("*_tests.blood", "package.lock")
    )
    manifest = root / "package.blood"
    manifest.write_text(
        "".join(
            line
            for line in manifest.read_text().splitlines(keepends=True)
            if "test_deps:" not in line
        )
    )
    return root


def _break_adapter(monkeypatch, before, after):
    """Change only the generated adapter. The direct Blood source stays intact."""
    archive = Build.archive

    def broken(build):
        path = build.source / "fibrin_bindings.blood"
        generated = path.read_text(encoding="utf-8")
        assert before in generated
        path.write_text(generated.replace(before, after), encoding="utf-8")
        archive(build)

    monkeypatch.setattr(Build, "archive", broken)


def test_dropped_argument_shrinks_and_replays(tmp_path, monkeypatch, capfd):
    root = create(tmp_path / "differential")
    with (root / "pyproject.toml").open("a") as file:
        file.write('\n[tool.fibrin.verify.add]\nreference = "tests/reference.py:sum_pair"\n')
    (root / "tests/reference.py").write_text("def sum_pair(a, b): return a + b\n")
    command = ["verify", str(root), "--offline"]
    with monkeypatch.context() as bad:
        _break_adapter(bad, ".r#add(a0, a1)", ".r#add(a0, a0)")
        assert main([*command, "--bindings", "--trials", "4", "--seed", "5"]) == 1
        out, err = capfd.readouterr()
        assert "binding mismatch in add(" in err and "from Blood" in err
        assert "2 passed" not in out
        token = re.search("fb1_[a-zA-Z0-9_-]+", err)[0]
        saved = cases.decode(token)
        assert saved.name == "add" and saved.probe is None
        draws = saved.choices
        assert len(draws) < 4 or sum(draws) <= 1
        assert main([*command, "--replay", token]) == 1
        out, repeated = capfd.readouterr()
        assert token in repeated and "Blood (" not in out
    (root / "tests/test_add.py").write_text("raise RuntimeError('unrelated')\n")
    assert main([*command, "--replay", token]) == 0
    assert "Replayed add successfully" in capfd.readouterr().out
    (root / "src/lib.blood").write_text("pub fn add(a: i32, b: i32) -> i32 { a + b }\n")
    assert main([*command, "--replay", token]) == 1
    assert "current function signature" in capfd.readouterr().err


def test_wrong_error_detail_is_observable(monkeypatch, capfd, errors):
    _break_adapter(monkeypatch, "py.Detail.Int(e.r#code)", "py.Detail.Int(42)")
    assert main(["verify", str(errors), "--offline", "--binding", "count"]) == 1
    err = capfd.readouterr().err
    assert "InputError.code expected" in err and "got 42" in err
    assert "fibrin verify --replay fb1_" in err


def test_wrong_file_name_is_observable(monkeypatch, capfd, errors):
    _break_adapter(
        monkeypatch,
        "py.io_error(e)",
        'py.io_error(std.sys.IoError { kind: e.kind, path: "changed" })',
    )
    assert main(["verify", str(errors), "--offline", "--binding", "raise_io"]) == 1
    err = capfd.readouterr().err
    assert "binding mismatch" in err and "changed" in err and "FileNotFoundError" in err


def test_errors_and_skipped_exports(capfd, errors):
    command = ["verify", str(errors), "--offline"]
    assert main([*command, "--bindings", "--seed", "0", "--trials", "24"]) == 0
    out = capfd.readouterr().out
    assert "callback_result (requires services)" in out
    assert "async_count (async function)" in out
    assert "count passed 24 cases" in out and "lookup_result passed" in out
    for name in ("standard", "raise_io", "override_io", "read_first", "read_sample"):
        assert f"{name} passed 24 cases" in out
    assert "exceptions)" in out and "conversion checks" in out
    assert main([*command, "--binding", "callback_result"]) == 1
    assert "cannot verify callback_result" in capfd.readouterr().err


def test_preconditions_ignore_quoted_defaults(tmp_path, capfd):
    root = create(tmp_path / "contracts")
    (root / "tests/test_add.py").unlink()
    (root / "tests").rmdir()
    (root / "src/lib.blood").write_text(
        'pub fn echo(text: str = "requires") -> str { text.clone() }\n'
        "pub fn limited(x: i64) -> i64 requires x < 12 { x }\n"
    )
    assert main(["verify", str(root), "--offline", "--bindings"]) == 0
    out = capfd.readouterr().out
    assert "echo passed 24 cases" in out
    assert "limited (has an input precondition)" in out


def test_f32_results_must_already_be_exactly_widened(tmp_path):
    # Simulate an adapter returning a Python double that rounds to the right f32.
    (tmp_path / "floats.py").write_text(
        "def rounded(): return 0.1\n"
        "def vector(): return [1.0, 0.1]\n"
        "def overflow(): return 1e120\n"
        "def missing(): return None\n"
        "def valid(): return [0.10000000149011612, -0.0, float('inf'), float('nan')]\n"
    )
    worker = Worker(sys.executable, "wheel", str(tmp_path), "floats", "")

    def call(name, kind):
        return worker.request(
            mode="call",
            name=name,
            case={},
            args=[],
            output=-1,
            fields=[],
            result={"kind": kind, "element": "f32"},
        )

    try:
        for kind in ("scalar", "option", "vector"):
            result = call("vector" if kind == "vector" else "rounded", kind)
            assert "f32" in result["problem"] and "0.1" in result["problem"]
        assert "f32" in call("overflow", "scalar")["problem"]
        assert call("missing", "option")["value"] is None
        values = call("valid", "vector")["value"]
        assert values[:3] == [0x3DCCCCCD, 0x80000000, 0x7F800000]
        assert values[3] & 0x7FFFFFFF > 0x7F800000
    finally:
        worker.close()


def test_verify_mutations_shapes_views_and_rejections(capfd):
    pytest.importorskip("numpy")
    names = [
        "add_at",
        "amplify_into",
        "materialize",
        "read_matrix",
        "amplify",
        "matrix_info",
        "copy_into",
        "scale_in_place",
        "echo_u64",
        "echo_bool",
        "echo_f32",
        "echo_complex",
        "multiply_first",
        "divide",
        "byte_at",
        "dot",
        "shift",
        "above",
    ]
    selection = [value for name in names for value in ("--binding", name)]
    assert main(["verify", str(FIXTURES / "arrays"), "--offline", *selection]) == 0
    out = capfd.readouterr().out
    for name in names:
        assert f"{name} passed 24 cases" in out
    assert f"Verified {len(names)} bindings, 0 skipped" in out
    assert re.search(r"amplify_into passed .* 12 conversion checks", out)
    assert re.search(r"echo_complex passed .* 1 conversion check\n", out)
    assert re.search(r"multiply_first passed .* 6 conversion checks", out)
    # Scalar and 3-D inputs make materialize fail. Discarded internal outputs
    # are unobservable, but caller-supplied destinations still get compared.
    assert re.search(r"materialize passed 24 cases \([1-9]\d* exceptions\)", out)


def test_unrepresentable_blood_result_identifies_the_source(capfd):
    pytest.importorskip("numpy")
    cmd = ["verify", str(FIXTURES / "arrays"), "--offline"]
    assert main([*cmd, "--binding", "invalid"]) == 1
    err = capfd.readouterr().err
    assert "Blood returned an invalid py.Array" in err and "py.Array.new" in err
    assert "Shape [5] requires 5 elements but received 1" in err
    token = re.search("fb1_[a-zA-Z0-9_-]+", err)[0]
    assert main([*cmd, "--replay", token]) == 1
    assert "Shape [5]" in capfd.readouterr().err


def test_wrong_stride_is_detected_and_replayable(tmp_path, monkeypatch, capfd):
    pytest.importorskip("numpy")
    root = create(tmp_path / "strided")
    (root / "src/lib.blood").write_text(
        "/// @py(borrow)\n"
        "pub fn sample(x: py.View<f64>) -> f64 fails { py.Error } { x.get([1, 1])? }\n"
    )
    command = ["verify", str(root), "--offline"]
    with monkeypatch.context() as bad:
        _break_adapter(bad, "strides: strides0.to_vec()", "strides: [0i64, 0i64]")
        assert main([*command, "--binding", "sample"]) == 1
        err = capfd.readouterr().err
        assert "binding mismatch in sample" in err
        token = re.search("fb1_[a-zA-Z0-9_-]+", err)[0]
        assert main([*command, "--replay", token]) == 1
        assert token in capfd.readouterr().err
    assert main([*command, "--replay", token]) == 0


def test_stdlib_only_buffers_with_and_without_layout(tmp_path, capfd):
    # Run the worker in a brand new interpreter without NumPy or Fibrin.
    env = tmp_path / "empty"
    venv.EnvBuilder(with_pip=False).create(env)
    python = env / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
    root = create(tmp_path / "plain_views")
    (root / "tests/test_add.py").unlink()
    (root / "tests").rmdir()
    (root / "src/lib.blood").write_text(
        '/// @py(borrow, out="target", like="source")\n'
        "pub fn copy(source: [i32], mut target: [i32], meta: py.Layout) {\n"
        "    assert meta.ndim() == 1\n"
        "    for i in 0..source.len { target[i] = source[i] }\n"
        "}\n"
        "/// @py(borrow)\n"
        "pub fn sample(x: py.View<f64>) -> f64 fails { py.Error } { x.get([0, 0])? }\n"
    )
    assert main(["verify", str(root), "--offline", "--bindings", "-i", str(python)]) == 0
    assert "Verified 2 bindings, 0 skipped" in capfd.readouterr().out


def test_no_verifiable_export_fails(tmp_path, capfd):
    root = create(tmp_path / "explicit_coverage")
    (root / "src/lib.blood").write_text("pub fn pair(n: i64) -> (i64, i64) { (n, n) }\n")
    command = ["verify", str(root), "--offline"]
    assert main([*command, "--bindings"]) == 1
    assert "no comparable bindings" in capfd.readouterr().err
    assert main([*command, "--binding", "unknown"]) == 1
    assert "unknown module function" in capfd.readouterr().err


@pytest.mark.parametrize("option", ["--blood-only", "--seeds", "--fuzz", "--replay"])
def test_reject_conflicting_modes(tmp_path, capfd, option):
    root = create(tmp_path / "conflicts")
    args = [option] if option == "--blood-only" else [option, "3"]
    assert main(["verify", str(root), "--bindings", *args]) == 1
    assert "use --bindings with" in capfd.readouterr().err


@pytest.mark.parametrize("text", ["fb1_!", "fb1_123", "fb1_" + "Z" * 8200, "fb1_e30"])
def test_only_replay_numeric_choices(text):
    with pytest.raises(FibrinError, match="invalid .*replay token"):
        cases.decode(text)


def test_child_crash_does_not_terminate_verifier():
    worker = Worker(sys.executable, "test")
    worker.cmd = [sys.executable, "-I", "-c", "import os; os._exit(91)"]
    with pytest.raises(FibrinError, match="worker terminated"):
        worker.start()
    assert worker.proc is None


def test_implicit_none_and_float_options(tmp_path, capfd):
    root = create(tmp_path / "optional_value")
    (root / "src/lib.blood").write_text(
        "pub fn optional(value: Option<f64>) -> Option<f64> { value }\n"
    )
    (root / "tests/test_add.py").unlink()
    (root / "tests").rmdir()
    assert main(["verify", str(root), "--bindings", "--offline"]) == 0
    assert "optional passed 24 cases" in capfd.readouterr().out


def test_complex_values_and_strided_buffers(tmp_path, capfd):
    pytest.importorskip("numpy")
    root = create(tmp_path / "complex_demo")
    (root / "tests/test_add.py").unlink()
    (root / "tests").rmdir()
    (root / "src/lib.blood").write_text(
        """
pub fn maybe(x: Option<py.Complex>) -> Option<py.Complex> { x }
pub fn vector(move x: Vec<py.Complex>) -> Vec<py.Complex> { x }

/// @py(borrow, nd, nogil, out="dest", like="x")
pub fn copy(x: [py.Complex], mut dest: [py.Complex]) {
    for i in 0..x.len { dest[i] = x[i] }
}

/// @py(borrow, nogil)
pub fn first(x: py.View<py.Complex>) -> py.Complex fails { py.Error } { x.get([0, 0])? }
"""
    )
    assert main(["verify", str(root), "--bindings", "--offline"]) == 0
    out = capfd.readouterr().out
    assert "Verified 4 bindings, 0 skipped" in out
    assert re.search(r"copy passed .* 12 conversion checks", out)


def test_multiple_rich_failures_and_exact_floating_point_fields(tmp_path, capfd):
    root = create(tmp_path / "rich_types")
    config = root / "pyproject.toml"
    config.write_text(config.read_text() + "\nrich-errors = true\n")
    (root / "tests/test_add.py").unlink()
    (root / "tests").rmdir()
    (root / "src/lib.blood").write_text(
        """
/// @py(exception="ValueError")
pub struct Bad { message: str, code: i64, weight: f32 }
/// @py(exception="LookupError")
pub enum Missing { All, Index(i64), Scale(f32), Hint { value: f64, extra: Option<f32> } }

pub fn choose(n: i64, value: f64) -> i64 fails { Bad, Missing, std.Overflow } {
    if n < 0 { fail Bad { message: "negative", code: n, weight: 0.1 } }
    if n == 0 { fail Missing.All }
    if n == 1 { fail Missing.Index(n) }
    if n == 2 { fail Missing.Scale(0.1) }
    if n == 3 { fail std.Overflow {} }
    if n == 4 { fail Missing.Hint { value, extra: .Some(0.1) } }
    n
}

pub fn key() fails { py.Error } { fail py.key_error("unknown name") }
pub fn ratio(x: f32) fails { Bad } { fail Bad { message: "failed", code: 0, weight: x } }
pub fn copy(values: Vec<f64>) -> Vec<f64> { values.clone() }
"""
    )
    assert main(["verify", str(root), "--bindings", "--offline"]) == 0
    assert "Verified 4 bindings, 0 skipped" in capfd.readouterr().out


def test_missing_numpy_cannot_silently_weaken_requested_verification(tmp_path, capfd):
    env = tmp_path / "without_numpy"
    venv.EnvBuilder(with_pip=False).create(env)
    python = env / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
    root = create(tmp_path / "strict_arrays")
    (root / "tests/test_add.py").unlink()
    (root / "tests").rmdir()
    (root / "src/lib.blood").write_text(
        "pub fn count(x: i64) -> i64 { x }\n"
        "pub fn keep(move x: py.Array<f64>) -> py.Array<f64> { x }\n"
    )
    baseline = tmp_path / "api.json"
    assert main(["inspect", str(root), "--offline", "--json"]) == 0
    baseline.write_text(capfd.readouterr().out)
    cmd = ["verify", str(root), "--offline", "-i", str(python)]
    assert main([*cmd, "--bindings"]) == 0
    assert "keep (needs NumPy)" in capfd.readouterr().out
    assert main([*cmd, "--fail-on-new-skips", str(baseline)]) == 1
    assert "cannot verify keep: install NumPy" in capfd.readouterr().err
    for selection in (["--binding", "count"], ["--replay", "token"]):
        assert main([*cmd, "--fail-on-new-skips", str(baseline), *selection]) == 1
        error = capfd.readouterr().err
        assert "full verification plan" in error and selection[0] in error
    (root / "ref.py").write_text("def keep(x): return x.copy()\n")
    with (root / "pyproject.toml").open("a") as file:
        file.write('\n[tool.fibrin.verify.keep]\nreference = "ref.py:keep"\n')
    assert main([*cmd, "--bindings"]) == 1
    assert "cannot verify keep: install NumPy" in capfd.readouterr().err

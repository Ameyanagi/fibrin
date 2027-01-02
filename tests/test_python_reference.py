"""Verify ports against the original Python implementation, including error paths."""

import json
import re
import shutil
import tarfile
import zipfile
from pathlib import Path

import pytest

from fibrin.cli import main
from fibrin.distribution import sdist, wheel
from fibrin.errors import FibrinError
from fibrin.project import Project
from fibrin.scaffold import create
from fibrin.toolchain import Target
from fibrin.verification import cases
from fibrin.verification.regressions import load

CLOCK = Path(__file__).parents[1] / "examples/clock"


@pytest.fixture
def clock(tmp_path):
    root = tmp_path / "clock"
    shutil.copytree(CLOCK, root, ignore=shutil.ignore_patterns(".fibrin", "dist", "__pycache__"))
    return root


def test_wrong_clock_minimizes_persists_and_replays(clock, capfd):
    command = ["verify", str(clock), "--offline"]
    saved = clock / "tests/fibrin/rounding.json"
    original = saved.read_bytes()
    saved.unlink()
    source = clock / "src/clock.blood"
    correct = source.read_text()
    source.write_text(correct.replace("000u64) /", "000u64 + rate / 2u64) /"))
    reference = clock / "tests/reference.py"
    reference.write_text(
        'print("loaded reference")\n'
        "def frame_to_ns(frame, fps=60):\n"
        "    assert 0 <= frame <= 119 and 1 <= fps <= 240\n"
        "    return frame * 1_000_000_000 // fps\n"
    )
    assert (
        main([*command, "--binding", "frame_to_ns", "--seed", "42", "--save-failure", str(saved)])
        == 1
    )
    out, err = capfd.readouterr()
    assert "6 conversion checks" in out
    assert "reference mismatch in frame_to_ns(frame=1)" in err
    assert "Python reference  16666666" in err
    assert "Direct Blood      16666667" in err and "Python wheel      16666667" in err
    token = re.search(r"fr1_[a-zA-Z0-9_-]+", err)[0]
    assert token == json.loads(saved.read_text())["replay"]
    assert cases.decode(token).name == "frame_to_ns"
    assert main([*command, "--replay", token]) == 1
    assert token in capfd.readouterr().err
    source.write_text(correct)
    assert main([*command, "--replay", "tests/fibrin/rounding.json"]) == 0
    saved.write_bytes(original)
    assert main([*command, "--bindings", "--trials", "32"]) == 0
    out = capfd.readouterr().out
    assert "Replayed frame_to_ns successfully" in out and "32 Python reference cases" in out
    config = clock / "pyproject.toml"
    config.write_text(config.read_text().replace("119", "118"))
    assert main([*command, "--replay", token]) == 1
    assert "reference configuration" in capfd.readouterr().err


def test_reference_is_a_test_input_only(clock, tmp_path):
    sentinel = tmp_path / "executed"
    (clock / "tests/reference.py").write_text(
        f"from pathlib import Path\nPath({str(sentinel)!r}).touch()\n"
    )
    project = Project.load(clock)
    with tarfile.open(sdist(project, tmp_path)) as src:
        assert any(n.endswith("/tests/reference.py") for n in src.getnames())
        assert any(n.endswith("/tests/fibrin/rounding.json") for n in src.getnames())
    with zipfile.ZipFile(wheel(project, Target.detect(), tmp_path, release=False)) as binary:
        assert not any("tests/" in n for n in binary.namelist())
    assert not sentinel.exists()


def test_reference_bounds_exclude_out_of_domain_defaults(clock, capfd):
    config = clock / "pyproject.toml"
    config.write_text(config.read_text().replace("[1, 240]", "[6, 6]"))
    (clock / "tests/fibrin/rounding.json").unlink()
    (clock / "tests/reference.py").write_text(
        "def frame_to_ns(frame, fps):\n"
        "    assert fps == 6\n"
        "    return frame * 1_000_000_000 // fps\n"
    )
    assert main(["verify", str(clock), "--binding", "frame_to_ns", "--offline"]) == 0
    output = capfd.readouterr().out
    assert "6 conversion checks" in output and "24 Python reference cases" in output


def test_reference_exceptions_and_mutations(tmp_path, capfd):
    pytest.importorskip("numpy")
    root = create(tmp_path / "ports")
    (root / "tests/test_add.py").unlink()
    (root / "src/lib.blood").write_text(
        '/// @py(exception="ValueError")\n'
        "pub struct InputError { message: str, code: i64 }\n"
        "pub fn count(n: i64) -> i64 fails { InputError } {\n"
        '    if n < 0 { fail InputError { message: "negative", code: n } }\n'
        "    n\n}\n"
        "/// @py(borrow, nd)\n"
        "pub fn scale(mut x: [f64]) { for i in 0..x.len { x[i] *= 2.0 } }\n"
    )
    with (root / "pyproject.toml").open("a") as config:
        config.write(
            'rich-errors = true\n[tool.fibrin.verify.count]\nreference="tests/original.py:count"\n'
            '[tool.fibrin.verify.scale]\nreference="tests/original.py:double"\n'
        )
    ref = root / "tests/original.py"
    source = (
        "class InputError(ValueError): pass\n"
        "def count(n):\n"
        "    if n < 0:\n"
        "        err = InputError('negative')\n"
        "        err.code = n\n"
        "        raise err\n"
        "    return n\n"
        "def double(x): x *= 2\n"
    )
    ref.write_text(source)
    cmd = ["verify", str(root), "--offline"]
    assert main([*cmd, "--bindings"]) == 0
    ref.write_text(source.replace("err.code = n", "err.code = 0").replace("x *= 2", "x *= 3"))
    assert main([*cmd, "--binding", "count"]) == 1
    assert "InputError.code expected" in capfd.readouterr().err
    assert main([*cmd, "--binding", "scale"]) == 1
    err = capfd.readouterr().err
    assert "writable buffer x differs" in err
    assert "scale(x=np.array(" in err and "dtype=np.float64" in err
    assert err.count("None  x=[") == 3


@pytest.mark.parametrize(
    "setting, message",
    [
        ('reference = "../x.py:func"', "project-relative"),
        ('reference = "tests/x.py:func()"', "identifier"),
        ('reference = "os.system"', "reference"),
        ('reference = "x.py:func"\nbounds = { x = [true, 10] }', "inclusive integers"),
        ('reference = "x.py:func"\nbounds = { x = [1, 0] }', "inclusive integers"),
        ('reference = "x.py:func"\nother = true', "unknown"),
    ],
)
def test_invalid_reference_metadata(tmp_path, setting, message):
    root = create(tmp_path / "ports")
    with (root / "pyproject.toml").open("a") as f:
        f.write("\n[tool.fibrin.verify.add]\n" + setting + "\n")
    with pytest.raises(FibrinError, match=message):
        Project.load(root)


def test_symlink_and_replay_are_data_only(tmp_path):
    root = create(tmp_path / "ports")
    (root / "tests/ref.py").symlink_to(tmp_path / "other.py")
    with (root / "pyproject.toml").open("a") as f:
        f.write('\n[tool.fibrin.verify.add]\nreference = "tests/ref.py:add"\n')
    with pytest.raises(FibrinError, match="leaves"):
        Project.load(root)
    payload = root / "input.json"
    payload.write_text('{"format":"fibrin-case-v1","replay":"exec(1)"}')
    with pytest.raises(FibrinError, match="invalid Fibrin regression"):
        load(payload)

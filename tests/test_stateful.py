"""A class with both committing failures and rolling-back traps."""

import re

import pytest

from fibrin.cli import main
from fibrin.compiler import Build
from fibrin.errors import FibrinError
from fibrin.project import Project
from fibrin.scaffold import create
from fibrin.verification.cases import decode

SOURCE = """namespace account

pub struct Counter { value: i64, moves: i64 }

pub fn Counter.new(start: i64 = 0) -> Counter fails { py.Error } {
    if start < 0 { fail py.value_error("negative start") }
    Counter { value: start, moves: 0 }
}
pub fn Counter.increment(mut c: Counter, by: i64 = 1) -> i64 {
    c.moves += 1
    c.value += by
    c.value
}
pub fn Counter.reject(mut c: Counter) fails { py.Error } {
    c.moves += 1
    fail py.value_error("rejected")
}
pub fn Counter.crash(mut c: Counter) {
    c.moves += 1
    assert c.moves < 0
}
pub fn Counter.seen(c: Counter) -> i64 { c.moves }
"""

MODEL = """class Expected:
    def __init__(self, start=0):
        if start < 0:
            raise ValueError("negative start")
        self.value = start
        self.moves = 0

    def increment(self, by=1):
        if not -(1<<63) <= self.value + by < 1<<63:
            raise OverflowError
        self.moves += 1
        self.value += by
        return self.value

    def reject(self):
        self.moves += 1
        raise ValueError("rejected")

    def crash(self):
        raise AssertionError

    def seen(self):
        return self.moves
"""

CONFIG = """
[tool.fibrin.verify.Counter]
methods = ["reject","increment","crash","seen"]
steps = 6
reference = "tests/reference.py:Expected"
"""


@pytest.fixture
def account(tmp_path):
    path = create(tmp_path / "account")
    (path / "tests/test_add.py").unlink()
    (path / "tests/reference.py").write_text(MODEL)
    (path / "src/lib.blood").write_text(SOURCE)
    with (path / "pyproject.toml").open("a") as f:
        f.write(CONFIG)
    return path


def test_public_constructor_and_methods_are_opt_in(tmp_path, capfd):
    path = create(tmp_path / "simple")
    (path / "tests/test_add.py").unlink()
    (path / "src/lib.blood").write_text(
        "pub fn answer() -> i64 { 42 }\n"
        "pub struct Pair { left: i64, right: i64 }\n"
        "pub fn Pair.swap(mut p: Pair) { let l = p.left; p.left = p.right; p.right = l }\n"
    )
    cmd = ["verify", str(path), "--offline", "--trials", "2"]
    assert main([*cmd, "--bindings"]) == 0
    assert "Pair (class)" in capfd.readouterr().out
    assert main([*cmd, "--binding", "Pair"]) == 0
    assert "Pair passed 2 sequences, 12 method calls" in capfd.readouterr().out
    with (path / "pyproject.toml").open("a") as f:
        f.write("\n[tool.fibrin.verify.Pair]\nsteps = 3\n")
    assert main([*cmd, "--bindings"]) == 0
    assert "Pair passed 2 sequences, 6 method calls" in capfd.readouterr().out


def test_commits_declared_errors_rolls_back_traps_and_continues(account, capfd):
    assert main(["verify", str(account), "--offline", "--bindings", "--trials", "3"]) == 0
    out = capfd.readouterr().out
    assert re.search(
        r"Counter passed 3 sequences, \d+ method calls, [1-9]\d* declared failures, [1-9]\d* traps with Python reference",
        out,
    )


def break_failure_commit(patch):
    archive = Build.archive

    def broken(build):
        path = build.source / "fibrin_bindings.blood"
        before = "    r#account.r#Counter.r#reject(mut instance)?"
        code = path.read_text()
        assert before in code
        path.write_text(code.replace(before, "    instance.moves += 1\n" + before))
        archive(build)

    patch.setattr(Build, "archive", broken)


def test_detects_lost_failure_commit_in_wheel_and_replays(account, monkeypatch, capfd):
    cmd = ["verify", str(account), "--offline"]
    with monkeypatch.context() as bad:
        break_failure_commit(bad)
        assert (
            main([*cmd, "--binding", "Counter", "--save-failure", "tests/fibrin/reject.json"]) == 1
        )
        err = capfd.readouterr().err
        assert "stateful binding mismatch in obj = Counter(" in err
        assert "obj.reject()" in err
        assert "Counter.moves expected 1, got 2 after a declared failure" in err
        token = re.search("fs1_[a-zA-Z0-9_-]+", err)[0]
        assert len(decode(token).choices) <= 5
        assert main([*cmd, "--replay", token]) == 1
        assert token in capfd.readouterr().err
    assert main([*cmd, "--replay", token]) == 0
    assert main([*cmd, "--bindings", "--trials", "1"]) == 0
    assert capfd.readouterr().out.count("Replayed Counter successfully") == 2
    path = account / "pyproject.toml"
    path.write_text(path.read_text().replace("steps = 6", "steps = 2"))
    assert main([*cmd, "--replay", token]) == 1
    assert "does not match" in capfd.readouterr().err


def test_saved_class_replay_without_random_opt_in(account, monkeypatch, capfd):
    path = account / "pyproject.toml"
    path.write_text(path.read_text().replace(CONFIG, ""))
    cmd = ["verify", str(account), "--offline", "--trials", "1"]
    with monkeypatch.context() as patch:
        break_failure_commit(patch)
        assert main([*cmd, "--binding", "Counter", "--save-failure", "tests/fibrin/case.json"]) == 1
        assert "after a declared failure" in capfd.readouterr().err
        assert main([*cmd, "--bindings"]) == 1
        assert "stateful binding mismatch" in capfd.readouterr().err
    assert main([*cmd, "--bindings"]) == 0
    out = capfd.readouterr().out
    assert "Replayed Counter successfully" in out
    assert "Counter passed" not in out
    assert main([*cmd, "--binding", "Counter"]) == 0
    assert "Counter passed 1 sequence," in capfd.readouterr().out


def test_invalid_python_model_state_after_trap(account, capfd):
    (account / "tests/reference.py").write_text(
        MODEL.replace("raise AssertionError", "self.moves += 1\n        raise AssertionError")
    )
    assert main(["verify", str(account), "--offline", "--bindings", "--trials", "1"]) == 1
    err = capfd.readouterr().err
    assert "stateful reference mismatch" in err and "after a trap" in err
    assert "obj.crash()" in err


@pytest.mark.parametrize(
    "line", ["steps = -1", "steps = 17", "steps = false", "methods = []", 'methods = ["a","a"]']
)
def test_bounded_class_configuration(tmp_path, line):
    root = create(tmp_path / "limits")
    with (root / "pyproject.toml").open("a") as f:
        f.write(f"\n[tool.fibrin.verify.Counter]\n{line}\n")
    with pytest.raises(FibrinError):
        Project.load(root)


def test_explicit_unsupported_method_fails(account, capfd):
    config = account / "pyproject.toml"
    config.write_text(config.read_text().replace('"reject"', '"rejected"'))
    assert main(["verify", str(account), "--offline", "--binding", "Counter"]) == 1
    assert "unknown instance method 'rejected'" in capfd.readouterr().err


def test_iteration_end_and_inplace_identity(tmp_path, capfd):
    root = create(tmp_path / "protocols")
    (root / "tests/test_add.py").unlink()
    (root / "src/lib.blood").write_text(
        "pub struct Countdown { current: i64 }\n"
        "pub fn Countdown.__next__(mut c: Countdown) -> Option<i64> {\n"
        "    if c.current <= 0 { return .None }\n"
        "    c.current -= 1\n"
        "    .Some(c.current + 1)\n"
        "}\n"
        "pub fn Countdown.__iadd__(mut c: Countdown, value: i64) { c.current += value }\n"
    )
    with (root / "pyproject.toml").open("a") as config:
        config.write(
            '\n[tool.fibrin.verify.Countdown]\nreference = "tests/reference.py:Countdown"\n'
            'methods = ["__next__", "__iadd__"]\nsteps = 4\n'
        )
    reference = root / "tests/reference.py"
    model = (
        "class Countdown:\n"
        "    def __init__(self, current): self.current = current\n"
        "    def __next__(self):\n"
        "        if self.current <= 0: raise StopIteration\n"
        "        self.current -= 1\n"
        "        return self.current + 1\n"
        "    def __iadd__(self, value):\n"
        "        self.current += value\n"
        "        return self\n"
    )
    reference.write_text(model)
    cmd = ["verify", str(root), "--offline", "--bindings", "--trials", "3"]
    assert main(cmd) == 0
    reference.write_text(model.replace("raise StopIteration", "return None"))
    assert main(cmd) == 1
    assert "expected StopIteration" in capfd.readouterr().err
    reference.write_text(model.replace("return self\n", "return None\n"))
    assert main(cmd) == 1
    assert "__iadd__ did not return the same object" in capfd.readouterr().err

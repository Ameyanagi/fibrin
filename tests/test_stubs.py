import subprocess
import sys
import zipfile


def test_generated_stubs(core_wheel, tmp_path):
    with zipfile.ZipFile(core_wheel) as archive:
        archive.extract("fibrin_probe.pyi", tmp_path)
    (tmp_path / "use.py").write_text(
        """\
from typing import assert_type
from fibrin_probe import Countdown, Counter, Message, Number, Point, Ticket, add, nested

assert_type(add(3, right=4), int)
assert_type(Counter(2).twice, int)
assert_type(nested([None, (1, "a")]), list[tuple[int, str] | None])
assert_type(next(Countdown(5)), int)
assert_type(list(Countdown(5)), list[int])
a = Number(3)
a += Number(1)
assert_type(a, Number)
assert_type(a + a, Number)
assert_type(Message.Text("hello"), Message.Text)
assert_type(Message.Ping().is_ping, bool)
assert_type(Message.Ping().shifted(), Message)
assert_type(Ticket(serial=1, zone="A").__replace__(serial=2), Ticket)
match Message.new("hello"):
    case Message.Text(value):
        assert_type(value, str)
    case Message.Move(x, row):
        assert_type(row, int)
match Point(1, 2):
    case Point(1, y):
        assert_type(y, float)
""",
        encoding="utf-8",
    )
    check = subprocess.run(
        [sys.executable, "-m", "mypy", "--strict", "fibrin_probe.pyi", "use.py"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
    )
    assert check.returncode == 0, check.stdout + check.stderr

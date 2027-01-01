import subprocess
import sys
import zipfile


def test_generated_stubs(core_wheel, tmp_path):
    with zipfile.ZipFile(core_wheel) as archive:
        archive.extract("fibrin_probe.pyi", tmp_path)
    (tmp_path / "use.py").write_text(
        """\
from typing import assert_type
from datetime import datetime, timedelta
from pathlib import Path
from uuid import UUID
from fibrin_probe import Countdown, Counter, Message, Number, Point, Ticket, add, nested
from fibrin_probe import Appointment, civil, large_sum, path_roundtrip, complex_conjugate

assert_type(add(3, right=4), int)
assert_type(Counter(2).twice, int)
assert_type(nested([None, (1, "a")]), list[tuple[int, str] | None])
assert_type(next(Countdown(5)), int)
assert_type(list(Countdown(5)), list[int])
a = Number(3)
a += Number(1)
assert_type(a, Number)
assert_type(a + a, Number)
assert_type(large_sum(2**100, 3), int)
assert_type(complex_conjugate(4j), complex)
assert_type(path_roundtrip(b"binary"), Path)
assert_type(path_roundtrip("name"), Path)
assert_type(civil(datetime.now()), datetime)
def read_record(value: Appointment) -> None:
    assert_type(value.id, UUID)
    assert_type(value.start, datetime)
    assert_type(value.length, timedelta)
    assert_type(value.path, Path)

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

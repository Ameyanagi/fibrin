import subprocess
import sys
import zipfile
from pathlib import Path

from fibrin.cli import main
from fibrin.scaffold import create


def check_stubs(tmp_path, *files):
    check = subprocess.run(
        [sys.executable, "-m", "mypy", "--strict", *files],
        cwd=tmp_path,
        capture_output=True,
        text=True,
    )
    assert check.returncode == 0, check.stdout + check.stderr


def test_minimal_stub_keeps_its_help_and_only_required_imports(tmp_path):
    import ast

    root = create(tmp_path / "math_demo")
    assert main(["stubgen", str(root), "-o", str(tmp_path)]) == 0
    source = (tmp_path / "math_demo.pyi").read_text()
    assert "from typing import Final\n" in source
    assert "from enum" not in source and "__future__" not in source
    function = next(n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef))
    assert len(function.body) == 1
    assert ast.get_docstring(function) == "Return the sum of two integers."


def test_rich_error_stubs(rich, tmp_path):
    stub = Path(rich.__file__).with_name("fibrin_errors.pyi").read_text()
    assert all(key not in stub for key in ("secret:", "hidden:", "internal:"))
    (tmp_path / "fibrin_errors.pyi").write_text(stub)
    (tmp_path / "use.py").write_text(
        """\
from typing import assert_type
from fibrin_errors import Details, InputError, LookupIssue, count, lookup

try:
    count(-1)
except InputError as exc:
    assert_type(exc.code, int | None)
    if exc.code is not None:
        assert_type(exc.code, int)

assert_type(Details("manual").weight, float | None)
assert_type(Details("manual").more, str | None)
try:
    lookup(5)
except LookupIssue.Expired as expired:
    assert_type(expired.id, int | None)
    assert_type(expired.temporary, bool | None)
except LookupIssue as issue:
    match issue:
        case LookupIssue.Index(value):
            assert_type(value, int | None)
        case LookupIssue.Range(lo, hi):
            assert_type(hi, int | None)
""",
        encoding="utf-8",
    )
    check_stubs(tmp_path, "fibrin_errors.pyi", "use.py")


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
    check_stubs(tmp_path, "fibrin_probe.pyi", "use.py")


def test_export_names_shadow_typing_helpers_and_builtins(tmp_path):
    root = create(tmp_path / "shadows")
    (root / "src/lib.blood").write_text(
        """\
namespace shadows

/// @py(name="Any", record, frozen)
pub struct Item { name: str }

/// @py(name="Enum")
pub enum Tag { One, Two }

/// @py(name="list")
pub fn entries(items: Vec<i64>) -> Vec<i64> { items.clone() }

/// @py(name="str")
pub fn echo(obj: py.Object) -> py.Object { obj }

/// @py(name="int")
pub fn size(n: i64) -> i64 { n }

/// @py(name="_fb_int")
pub const OTHER: i64 = 4

/// @py(name="_abc")
pub const ABC: i64 = 5

/// @py(name="property")
pub const PROP: i64 = 2

pub fn tag(t: Tag) -> Tag { t.clone() }
pub fn same(item: Item) -> Item { item.clone() }
pub fn data(move items: Vec<(str, Item)>) -> Vec<(str, Item)> { items }
"""
    )
    assert main(["stubgen", str(root), "-o", str(tmp_path)]) == 0
    (tmp_path / "use.py").write_text(
        """\
from typing import Any, assert_type
import shadows as m

assert_type(m.int(3), int)
assert_type(m.list(range(3)), list[int])
assert_type(m.str(object()), Any)
item = m.Any("hi")
assert_type(item.name, str)
assert_type(m.same(item), m.Any)
assert_type(m.tag(m.Enum.One), m.Enum)
assert_type(m.data([("a", item)]), list[tuple[str, m.Any]])
"""
    )
    check_stubs(tmp_path, "shadows.pyi", "use.py")

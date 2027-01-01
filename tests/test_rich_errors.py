"""Check generated adapters and Python exception semantics against a real wheel."""

import asyncio
import errno
import pickle
import sys
from array import array
from concurrent.futures import ThreadPoolExecutor

import pytest


def test_same_struct_error_on_every_path(rich):
    assert rich.count(5) == rich.result_count(5) == 5
    assert rich.InputError.__doc__ == "The input failed validation."
    assert rich.InputError("manual").code is None
    assert rich.native_error("InputError").code is None
    for n in (-1, -(2**63)):
        values = array("q", [n])
        for fn, args in [
            (rich.count, (n,)),
            (rich.result_count, (n,)),
            (rich.mixed, (n, str)),
            (rich.checked_list, ([3, n, -2],)),
            (rich.first, (values,)),
            (rich.first_result, (values,)),
        ]:
            with pytest.raises(rich.InputError) as caught:
                fn(*args)
            e = caught.value
            assert type(e) is rich.InputError and isinstance(e, ValueError)
            assert e.args == ("expected a non-negative count",)
            assert str(e) == e.args[0] and e.code == n
            assert pickle.loads(pickle.dumps(e)).code == n
        values.append(4)
        values[0] = 7
        assert rich.first(values) == rich.first_result(values) == 7
    assert rich.checked_list([1, 3]) == [1, 3]


def test_detached_async_failure(rich):
    async def run():
        with pytest.raises(rich.InputError) as raised:
            await rich.async_count(-71)
        assert raised.value.code == -71
        assert await rich.async_count(8) == 8

    asyncio.run(run())


def test_public_scalar_fields_and_privacy(rich):
    for present in (True, False):
        with pytest.raises(rich.Details) as caught:
            rich.details(present)
        e = caught.value
        assert str(e) == "bad input"
        assert vars(e) == {
            "status": 2**64 - 1,
            "retry": False,
            "weight": 1.25,
            "label": "試験",
            "more": "why" if present else None,
            "cause": -3 if present else None,
        }
        assert e.retry is False
        assert e.__cause__ is None and e.__context__ is None
        for key in ("secret", "hidden", "internal", "code", "message"):
            assert not hasattr(e, key)
    with pytest.raises(rich.NoMessage) as caught:
        rich.private_message()
    assert caught.value.args == ("private_message failed",)
    assert vars(caught.value) == {"code": 13}


@pytest.mark.parametrize(
    "tag,variant,message,fields",
    [
        (0, "Absent", "Absent", {}),
        (1, "Unknown", "missing value", {"value": "missing value"}),
        (2, "Index", "Index(2)", {"value": 2}),
        (3, "Range", "Range(3, 5)", {"item0": 3, "item1": 5}),
        (4, "Details", "invalid index", {"index": 4}),
        (
            5,
            "Expired",
            "Expired(18446744073709551615, false)",
            {"id": 2**64 - 1, "temporary": False},
        ),
        (6, "Opaque", "Opaque(...)", {}),
        (7, "Maybe", "Maybe(...)", {"value": "maybe"}),
    ],
)
def test_nested_variants(rich, tag, variant, message, fields):
    cls = getattr(rich.LookupIssue, variant)
    assert cls.__module__ == rich.__name__
    assert cls.__qualname__ == f"LookupIssue.{variant}"
    assert cls.__match_args__ == tuple(fields)
    assert issubclass(cls, rich.LookupIssue) and issubclass(cls, LookupError)
    assert all(getattr(cls("manual"), name) is None for name in fields)
    assert type(rich.native_error(cls.__qualname__)) is cls
    for fn in (rich.lookup, rich.lookup_result, lambda n: rich.mixed(n, str)):
        with pytest.raises(rich.LookupIssue) as caught:
            fn(tag)
        e = caught.value
        assert type(e) is cls
        assert e.args == (message,)
        assert vars(e) == fields
        assert rich.matches(e, "LookupIssue")
        assert rich.matches(e, cls.__qualname__)
        assert not rich.matches(e, "InputError")
        restored = pickle.loads(pickle.dumps(e))
        assert type(restored) is cls and vars(restored) == fields


def test_catch_and_match_variants(rich):
    assert rich.LookupIssue.Expired.__doc__ == "An expired record."
    assert not hasattr(rich, "Expired")
    try:
        rich.lookup(5)
    except rich.LookupIssue.Expired as e:
        assert e.id == 2**64 - 1 and e.temporary is False
    else:
        pytest.fail("expected a nested exception")
    with pytest.raises(LookupError) as caught:
        rich.lookup(3)
    match caught.value:
        case rich.LookupIssue.Range(low, high):
            assert (low, high) == (3, 5)
        case _:
            pytest.fail("expected a positional pattern")
    with pytest.raises(TypeError, match="nested exception"):
        rich.matches(caught.value, "LookupIssue.args")
    with pytest.raises(AttributeError):
        rich.matches(caught.value, "LookupIssue.Missing")


def test_exact_overrides_and_explicit_show(rich):
    for fn, args, expected, text in [
        (rich.override_lookup, (2,), IndexError, "Index(2)"),
        (rich.first_override, (array("q", [-3]),), IndexError, "expected a non-negative count"),
        (rich.override_mixed, (-3, str), ArithmeticError, "expected a non-negative count"),
        (rich.override_mixed, (0, str), ArithmeticError, "malformed input at byte 3"),
    ]:
        with pytest.raises(expected) as caught:
            fn(*args)
        assert type(caught.value) is expected
        assert caught.value.args == (text,) and vars(caught.value) == {}
    with pytest.raises(rich.InputError, match="invalid count -3") as caught:
        rich.shown(-3, str)
    assert caught.value.code == -3
    with pytest.raises(RuntimeError, match="only 5 items left"):
        rich.shown(6, str)
    with pytest.raises(RuntimeError, match="mixed failed"):
        rich.mixed(10, str)
    assert not hasattr(rich, "Exhausted")
    assert rich.mixed(8, str) == "8"


def test_mixed_rows_preserve_callback_identity_and_context(rich):
    def callback(_):
        try:
            raise OSError("inner")
        except OSError:
            raise original from cause

    for fn, n in (
        (rich.mixed, 8),
        (rich.override_mixed, 1),
        (rich.shown, 3),
        (rich.callback_result, 9),
    ):
        original = KeyError("from callback")
        cause = RuntimeError("root cause")
        original.add_note("retained")
        try:
            raise ValueError("outer")
        except ValueError as outer:
            with pytest.raises(KeyError) as caught:
                fn(n, callback)
            assert caught.value is original
            assert original.__cause__ is cause and original.__notes__ == ["retained"]
            assert str(original.__context__) == "inner"
            assert caught.traceback[-1].name == "callback"
            with pytest.raises(rich.InputError) as mapped:
                rich.count(-9)
            assert mapped.value.__context__ is outer


@pytest.mark.parametrize(
    "kind,number,cls",
    [
        (0, errno.ENOENT, FileNotFoundError),
        (1, errno.EACCES, PermissionError),
        (2, errno.EPERM, PermissionError),
        (3, errno.EEXIST, FileExistsError),
        (4, errno.ENOTDIR, NotADirectoryError),
        (5, errno.EISDIR, IsADirectoryError),
        (6, errno.EINVAL, OSError),
        (7, errno.ENOTEMPTY, OSError),
        (8, errno.ETIMEDOUT, TimeoutError),
        (9, errno.EPIPE, BrokenPipeError),
        (10, errno.EAGAIN, BlockingIOError),
        (12, 0, OSError),
        (12, -701, OSError),
        (12, 790123, OSError),
        (12, errno.ENOENT, FileNotFoundError),
        (12, errno.ECONNREFUSED, ConnectionRefusedError),
    ],
)
def test_platform_error(rich, kind, number, cls):
    for path in ("", "試験.dat"):
        with pytest.raises(cls) as caught:
            rich.raise_io(kind, path, number if kind == 12 else 0)
        e = caught.value
        assert type(e) is cls and e.errno == number
        assert e.filename == (path or None)
        assert e.args == (number, e.strerror)
        assert e.strerror and "[Errno None]" not in str(e)
        if path:
            assert str(e).count(path) == 1


def test_eof_has_no_made_up_number(rich):
    with pytest.raises(OSError) as caught:
        rich.raise_io(11, "sample.bin")
    assert caught.value.errno is None
    assert "[Errno None]" not in str(caught.value)
    assert "sample.bin" in str(caught.value)


def test_standard_errors_and_first_failure(rich):
    for tag, cls, message in (
        (0, OverflowError, "arithmetic overflow"),
        (1, ZeroDivisionError, "division by zero"),
        (2, LookupError, "not found"),
    ):
        with pytest.raises(cls, match=message) as caught:
            rich.standard(tag)
        assert type(caught.value) is cls
    with pytest.raises(FileNotFoundError) as caught:
        rich.standard(3)
    assert caught.value.errno == errno.ENOENT and caught.value.filename is None
    with pytest.raises(ValueError, match="malformed input at byte 23"):
        rich.mixed(11, str)
    assert rich.parse_json("123") == 123 and rich.nested_parse("123") == [123]
    with pytest.raises(ValueError, match="expected i64") as direct:
        rich.parse_json('"abc"')
    with pytest.raises(ValueError) as nested:
        rich.nested_parse('"abc"')
    assert direct.value.args == nested.value.args


def test_filesystem_mixed_failures_and_borrowed_io(rich):
    assert rich.read_sample("ok") == "A"
    with pytest.raises(FileNotFoundError) as caught:
        rich.read_sample("missing")
    assert caught.value.filename == "missing" and caught.value.errno == errno.ENOENT
    assert rich.match_io("missing") == (True, str(caught.value))
    with pytest.raises(ValueError, match="malformed input at byte 1"):
        rich.read_sample("bad")
    data = array("q")
    with pytest.raises(FileNotFoundError) as caught:
        rich.read_first(data)
    assert caught.value.filename == "input" and caught.value.errno == errno.ENOENT
    data.append(37)
    assert rich.read_first(data) == 37
    with pytest.raises(ValueError, match="missing") as caught:
        rich.override_io("missing")
    assert type(caught.value) is ValueError


@pytest.mark.parametrize("stage", ["constructor", "setter"])
def test_reentrant_construction_failure_releases_buffer(rich, monkeypatch, stage):
    original = MemoryError("simulated allocation failure")
    data = array("q", [-7])
    calls = []

    class Reentrant(rich.InputError):
        def __init__(self, message):
            data.append(1)
            assert rich.result_count(8) == 8
            calls.append("constructor")
            if stage == "constructor":
                raise original
            super().__init__(message)

        def __setattr__(self, name, value):
            if name == "code":
                data.append(2)
                assert rich.lookup(8) == 8
                calls.append("setter")
                raise original
            super().__setattr__(name, value)

    with monkeypatch.context() as ctx:
        ctx.setattr(rich, "InputError", Reentrant)
        with pytest.raises(MemoryError) as caught:
            rich.first_result(data)
        assert caught.value is original
        assert calls == (["constructor"] if stage == "constructor" else ["constructor", "setter"])
    data.append(3)
    with pytest.raises(rich.InputError) as caught:
        rich.first(data)
    assert caught.value.code == -7


@pytest.mark.skipif(sys.version_info < (3, 12), reason="requires Python buffer exporters")
def test_exporter_reentry_while_outer_error_is_saved(rich):
    events = []

    class Exporter:
        def __buffer__(self, flags):
            return memoryview(array("q", [-7]))

        def __release_buffer__(self, buffer):
            events.append("release")
            try:
                rich.first(array("q", [-55]))
            except rich.InputError as inner:
                events.append(inner.code)

    with pytest.raises(rich.InputError) as caught:
        rich.first(Exporter())
    events.append(caught.value.code)
    assert events == ["release", -55, -7]


def test_concurrent_failures_are_isolated(rich):
    def worker(worker_id):
        data = array("q", [0])
        for index in range(250):
            data[0] = -(worker_id * 250 + index + 1)
            try:
                rich.first(data)
            except rich.InputError as exc:
                assert exc.code == data[0]
            else:
                pytest.fail("missing exception")
            data.append(index)
            assert data.pop() == index
            assert rich.count(index) == index

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(worker, range(4)))

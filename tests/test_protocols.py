import operator

import pytest


def test_number_slots(core):
    a, b = core.Number(7), core.Number(3)
    assert repr(a) == "Number(7)"
    assert str(b) == "3"
    assert a and not core.Number(0)
    assert int(a) == 7
    assert float(a) == 7.0
    assert operator.index(b) == 3
    assert (+a).n == 7
    assert (-b).n == -3
    assert abs(-a) == 7
    assert (a + b).n == 10
    assert (3 + a).n == 10
    assert a - 4 == 3
    assert 4 - a == -3
    assert a * 6 == 42
    assert a // 2 == 3
    assert b**3 == 27
    assert pow(b, 3, 5) == 2
    assert a() == 7
    assert b(offset=19) == 22
    alias = a
    a += core.Number(10)
    assert a is alias
    assert a.n == 17
    with pytest.raises(ZeroDivisionError):
        a.divide(0)
    assert a.n == 17
    a.divide(3)
    assert a.n == 6
    with pytest.raises(ZeroDivisionError):
        a // 0
    assert a.n == 6


def test_comparisons_and_fallback(core):
    class Reflected:
        def __radd__(self, lhs):
            return lhs.n

    a, b = core.Number(7), core.Number(3)
    assert a == core.Number(7)
    assert a != b
    assert a > b
    assert b < a
    assert hash(a) == hash(7)
    assert hash(core.Number(-1)) == -2
    assert a.__eq__(3) is NotImplemented
    assert a != 7
    assert a.__add__(object()) is NotImplemented
    assert a + Reflected() == 7
    with pytest.raises(TypeError):
        a + "abc"


def test_collection_slots(core):
    shelf = core.Shelf([1, 3, 4])
    assert len(shelf) == 3
    assert list(shelf) == [1, 3, 4]
    assert shelf[-1] == 4
    assert 3 in shelf
    assert 15 not in shelf
    shelf[-1] = 10
    assert list(reversed(shelf)) == [10, 3, 1]
    del shelf[0]
    assert list(shelf) == [3, 10]
    with pytest.raises(IndexError, match="bad shelf index"):
        shelf[7] = 9
    with pytest.raises(IndexError):
        del shelf[10]
    assert list(shelf) == [3, 10]


def test_iterator(core):
    assert list(core.Nones(2)) == [None, None]
    countdown = core.Countdown(4)
    assert iter(countdown) is countdown
    assert next(countdown) == 4
    assert list(countdown) == [3, 2, 1]
    assert next(countdown, "done") == "done"
    with pytest.raises(StopIteration):
        next(countdown)


def test_recycled_native_storage(core):
    # This crosses the Blood runtime's per-handle limit on old implementations.
    values = [core.Number(i) for i in range(100_000)]
    assert values[65_536].n == 65_536
    del values[::2]
    replacements = [core.Number(-i) for i in range(50_000)]
    assert sum(n.n for n in values) == sum(range(1, 100_000, 2))
    assert sum(n.n for n in replacements) == -sum(range(50_000))


def test_attribute_fallback(core):
    label = core.Label("abc")
    assert label.text == label.alias == "abc"
    assert not hasattr(label, "missing")


def test_context_manager(core):
    ctx = core.Context(False)
    with ctx as value:
        assert value is ctx
        assert not value.closed
    assert ctx.closed
    ctx.closed = False
    with pytest.raises(ArithmeticError), ctx:
        raise ArithmeticError
    assert ctx.closed

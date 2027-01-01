import gc
import weakref
from concurrent.futures import ThreadPoolExecutor

import pytest


class Token:
    pass


def test_weakrefs_and_dynamic_attributes(core):
    def cycle():
        cell = core.Cell(12)
        assert vars(cell) == {}
        cell.note = "Python"
        assert cell.__dict__ == {"note": "Python"}
        cell.__dict__ = {"other": cell}
        assert cell.other is cell
        return weakref.ref(cell)

    ref = cycle()
    gc.collect()
    assert ref() is None
    point = core.Point(1.0, 2.0)
    ref = weakref.ref(point)
    assert ref() is point
    with pytest.raises(AttributeError):
        point.note = "Python"
    del point
    gc.collect()
    assert ref() is None


def test_record_patterns(core):
    point = core.Point(1, 2)
    assert core.Point.__match_args__ == ("x", "y")
    match point:
        case core.Point(1, y):
            assert y == 2
        case _:
            pytest.fail("positional record pattern failed")


def test_persistent_identity_and_release(core):
    obj = Token()
    ref = weakref.ref(obj)
    cell = core.Cell(obj)
    assert gc.is_tracked(cell)
    del obj
    gc.collect()
    assert ref() is not None
    assert cell.value is ref()
    second = Token()
    assert cell.replace(second) is ref()
    gc.collect()
    assert ref() is None
    assert cell.value is second
    cell.value = cell
    assert cell.value is cell


def test_callback_in_a_private_field(core):
    event = core.Event(lambda x: x + 1)
    assert not hasattr(event, "callback")
    assert event(41) == 42
    with ThreadPoolExecutor(max_workers=1) as pool:
        assert pool.submit(event, 3).result(timeout=10) == 4
    error = RuntimeError("callback failed")

    def fail(value):
        raise error

    with pytest.raises(RuntimeError) as info:
        core.Event(fail)(None)
    assert info.value is error


def test_native_copy_preserves_python_identity(core):
    token = Token()
    first, second = core.Cell(token), core.Cell(None)
    assert core.cell_pair(first, second) == (token, None)
    assert core.cell_pair(first, first) == (token, token)
    other = core.copy_cell(first)
    first.value = None
    assert other.value is token


def test_lazy_reference_index_survives_argument_collection(core):
    items = [Token() for _ in range(350)]
    first, second = core.Cell(items[0]), core.Cell(items[-1])
    assert core.cell_pair(first, second) == (items[0], items[-1])
    history = core.History(items)
    assert history.last_after(lambda: None) is items[-1]
    ref = weakref.ref(items[-1])
    del items, first, second
    gc.collect()
    assert ref() is not None
    history.replace(None)
    gc.collect()
    assert ref() is None


def test_nested_references(core):
    a, b = Token(), Token()
    ref = weakref.ref(a)
    registry = core.Registry({"one": [None, (1, a), (2, a)]}, core.Cell(b))
    del a
    gc.collect()
    assert ref() is not None
    assert registry.entries == {"one": [None, (1, ref()), (2, ref())]}
    assert registry.cell.value is b
    registry.clear()
    gc.collect()
    assert ref() is None
    assert registry.cell.value is b


def test_cycle_collection(core):
    class Child(core.Cell):
        pass

    def cycle(cls):
        obj = Token()
        obj.cell = cls(obj)
        return weakref.ref(obj)

    refs = [cycle(cls) for cls in (core.Cell, Child) for _ in range(40)]
    gc.collect()
    assert all(ref() is None for ref in refs)


def test_commit_and_trap(core):
    before, after = Token(), Token()
    cell = core.Cell(before)
    with pytest.raises(ZeroDivisionError):
        cell.trap_update(after, 0)
    assert cell.value is before
    with pytest.raises(ValueError, match="changed"):
        cell.fail_update(after)
    assert cell.value is after


def test_finalizer_can_reenter_owner(core):
    observed = []

    class Observer:
        def __del__(self):
            observed.append(self.cell.value)

    value = Observer()
    cell = core.Cell(value)
    value.cell = cell
    del value
    cell.value = 42
    gc.collect()
    assert observed == [42]

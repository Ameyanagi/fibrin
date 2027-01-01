import array
import asyncio
import concurrent.futures
import gc
import inspect
import math
import sys
import threading
import weakref

import pytest


def test_names_and_docs(core):
    assert core.__version__ == "1.2.3"
    assert core.__doc__ == "Exercise native bindings"
    assert core.ANSWER == 42
    assert inspect.isbuiltin(core.add)
    assert core.add.__doc__ == "Add two numbers."
    assert str(inspect.signature(core.add)) == "(left, /, right=1)"
    assert str(inspect.signature(core.collect)) == "(first, *rest, scale=2, **named)"
    assert str(inspect.signature(core.Counter)) == "(start=0)"
    assert str(inspect.signature(core.Counter.increment)) == "(self, /, by=1)"
    assert str(inspect.signature(core.Counter().increment)) == "(by=1)"
    assert core.Counter.__module__ == core.__name__


@pytest.mark.parametrize("n", [0, 1, 8, 9, 1000])
def test_object_slices(core, n):
    class Target:
        def receive(self, *args, **kwargs):
            return self, args, kwargs

    target = Target()
    args = [object() for _ in range(n)]
    assert core.sequences(args) == (args, tuple(args))
    assert core.call_named(target, "receive", args) == (target, tuple(args), {})
    kw = {"x": object()}
    assert core.call_named(target, "receive", args, kw) == (target, tuple(args), kw)
    with pytest.raises(AttributeError):
        core.call_named(target, "missing", args)
    with pytest.raises(TypeError, match="dict"):
        core.call_named(target, "receive", args, 12)


def test_method_descriptors(core):
    class Target:
        @property
        def fn(self):
            return lambda x: x + 1

        @property
        def fails(self):
            raise ValueError("descriptor")

    assert core.call_named(Target(), "fn", [41]) == 42
    assert core.call_named("ab", "upper", []) == "AB"
    with pytest.raises(ValueError, match="descriptor"):
        core.call_named(Target(), "fails", [])


def test_dynamic_names_and_replaced_methods(core):
    class Target:
        pass

    target = Target()
    names = ["", "a\0b", "☃", "x" * 64, "y" * 65, "a1b", "a2b"]
    for name in names:
        value = object()
        assert core.take_attribute(target, name, value) is value
        assert not hasattr(target, name)
        setattr(target, name, lambda key=name: key)
    for name in names * 2:
        assert core.call_named(target, name, []) == name
    target.a1b = lambda: 42
    assert core.call_named(target, "a1b", []) == 42
    ref = weakref.ref(target)
    del target
    gc.collect()
    assert ref() is None


def test_binding(core):
    assert core.add(4) == 5
    assert core.add(3, right=6) == 9
    assert core.collect(1, 2, 3, scale=4, a=5, b=6) == 68
    assert core.collect(first=7) == 14
    for args, kwargs in (
        ((), {}),
        ((3, 2, 1), {}),
        ((), {"left": 3}),
        ((3, 4), {"right": 5}),
        ((3,), {"bad": 4}),
    ):
        with pytest.raises(TypeError):
            core.add(*args, **kwargs)


@pytest.mark.parametrize("value", [-128, -1, 0, 1, 127])
def test_i8(core, value):
    assert core.signed(value) == value


def test_scalar_validation(core):
    for value in (-129, 128, 2**200):
        with pytest.raises(OverflowError):
            core.signed(value)
    assert core.unsigned(2**64 - 1) == 2**64 - 1
    for value in (-1, 2**64):
        with pytest.raises(OverflowError):
            core.unsigned(value)
    assert core.boolean(True) is True
    for value in (1, None, []):
        with pytest.raises(TypeError):
            core.boolean(value)
    for value in ("1", 0.5, False):
        with pytest.raises(TypeError):
            core.signed(value)
    assert math.isnan(core.narrow(float("nan")))
    assert core.narrow(float("inf")) == float("inf")
    with pytest.raises(OverflowError):
        core.narrow(1e100)
    assert core.nothing() is None


def test_unicode_and_bytes(core):
    assert core.greeting() == "Hello, world"
    for value in ("", "🍇", "世界\0a", "A" * 1024):
        assert core.greeting(value) == "Hello, " + value
    with pytest.raises(UnicodeEncodeError):
        core.greeting("\ud800")
    with pytest.raises(TypeError):
        core.greeting(b"abc")
    assert core.binary(b"") == b""
    assert core.binary(b"a\0b\xff") == b"a\0b\xff"
    assert core.binary(memoryview(bytearray(range(10)))[::-2]) == bytes(range(9, 0, -2))


def test_nested_collections(core):
    items = [(1, "A"), None, (-2, "🚀")]
    assert core.nested(iter(items)) == items
    for bad in ([(1, 2)], [("a", "a")], [(1,)], [[1, "a"]]):
        with pytest.raises(TypeError):
            core.nested(bad)
    assert core.dictionary({"a": [3], "b": []}) == {"a": [3], "b": []}
    assert core.unique(["a", "b", "a"]) == {"a", "b"}


def test_identity_and_cleanup(core):
    class Value:
        pass

    item = Value()
    ref = weakref.ref(item)
    refs = sys.getrefcount(item)
    for _ in range(1000):
        assert core.echo(item) is item
        assert core.dispatch(lambda _, value=item: value, 1) is item
    assert sys.getrefcount(item) == refs
    del item
    gc.collect()
    assert ref() is None


def test_python_calls(core):
    assert core.imports(16) == 4
    assert core.dispatch(core.add, 2) == 3
    assert core.callback_kwargs(lambda *, name: name, "Ada") == "Ada"
    with pytest.raises(ValueError) as original:
        math.sqrt(-1.0)
    with pytest.raises(ValueError) as caught:
        core.imports(-1)
    assert caught.value.args == original.value.args
    with pytest.raises(TypeError):
        core.dispatch(None, 1)


def test_exception_identity(core):
    original = LookupError("missing")

    def fail(x):
        raise original

    with pytest.raises(LookupError) as caught:
        core.dispatch(fail, 1)
    assert caught.value is original
    assert caught.traceback[-1].name == "fail"
    with pytest.raises(ValueError, match="expected positive"):
        core.positive(-1)
    assert core.positive(2) == 2
    with pytest.raises(core.DomainError, match="zero"):
        core.checked(0)
    assert core.checked(1) == 1


def test_trap_restores_thread_state(core):
    for _ in range(10):
        with pytest.raises(OverflowError):
            core.add(2**63 - 1)
        assert core.add(0) == 1


def test_enum(core):
    assert core.echo_color(core.Color.Red) is core.Color.Red
    assert core.Color.Blue.name == "Blue"
    assert core.Color.__module__ == core.__name__
    with pytest.raises(TypeError):
        core.echo_color("Red")


def test_buffer(core):
    data = array.array("i", [1, 2, 3, 4])
    assert core.probe_buffer(data) == ("i", 16, False, [4], [4])
    view = memoryview(data)[::-1]
    assert core.probe_buffer(view)[-1] == [-4]
    with pytest.raises(BufferError):
        core.patch(view, 0, 1)
    raw = bytearray(b"hello")
    core.patch(raw, 1, ord("a"))
    assert raw == b"hallo"
    core.patch(memoryview(raw)[1:], 0, ord("a"))
    assert core.binary(memoryview(raw)[::-1]) == b"ollah"
    with pytest.raises(IndexError):
        core.patch(raw, 5, 0)
    raw.extend(b"!")
    with pytest.raises(BufferError):
        core.patch(b"x", 0, 0)


def test_class_and_properties(core):
    c = core.Counter(start=10)
    assert c.increment() == 11
    assert c.value == 11
    c.value = 4
    assert c.twice == 8
    c.twice = 18
    assert c.value == 9
    assert c.plus(c).value == 18
    assert core.Counter.zero().value == 0
    assert core.Counter.owner() is core.Counter
    assert type(c) is core.Counter
    with pytest.raises(AttributeError):
        del c.value
    p = core.Point(x=3.0, y=4.0)
    assert p.norm() == 5.0
    assert core.identity(p).y == 4.0
    with pytest.raises(AttributeError):
        p.x = 4
    with pytest.raises(TypeError):
        core.identity(c)


def test_subclass_and_real_type_check(core):
    class Sub(core.Counter):
        pass

    s = Sub(4)
    s.note = "python"
    assert s.increment(3) == 7
    assert Sub.owner() is Sub
    ref = weakref.ref(s)
    del s
    gc.collect()
    assert ref() is None

    class Pretender:
        __class__ = core.Point

    with pytest.raises(TypeError):
        core.identity(Pretender())


def test_reentrant_borrow(core):
    c = core.Counter()
    with pytest.raises(RuntimeError, match="borrowed"):
        c.reenter(c.increment)
    assert c.increment() == 2
    assert c.reenter(lambda: core.Counter(9).value) == 9


def test_thread_transfer(core):
    c = core.Counter()
    lock = threading.Lock()

    def increment(i):
        with lock:
            return c.increment()

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        values = pool.map(increment, range(2000))
        assert sorted(values) == list(range(1, 2001))
        borrowed = pool.submit(core.Counter, 81).result()
    assert borrowed.increment() == 82


def test_asyncio(core):
    class Sub(core.Counter):
        pass

    async def exercise():
        assert await asyncio.gather(core.square(3), core.square(4)) == [9, 16]
        with pytest.raises(OverflowError):
            await core.square(2**62)
        assert await core.Counter.async_owner(value=42) == (core.Counter, 42)
        assert await Sub.async_owner() == (Sub, 0)
        assert await Sub().async_owner(7) == (Sub, 7)
        assert await Sub(4).async_add(by=3) == 7
        assert (await Sub.async_zero()).value == 0
        with pytest.raises(TypeError):
            await Sub.async_owner("bad")

    asyncio.run(exercise())

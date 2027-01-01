import gc
import subprocess
import sys
import textwrap
import weakref
from pathlib import Path

import pytest


def test_collections_release_temporaries_eagerly(core):
    class Value:
        def __index__(self):
            return 1

    def source(n):
        previous = None
        for _ in range(n):
            if previous is not None:
                assert previous() is None
            item = Value()
            previous = weakref.ref(item)
            yield item
            del item

    assert core.scoped_sum(source(10000)) == 10000
    assert core.sum_input(source(10000)) == 10000
    assert core.sum_input(range(50000)) == sum(range(50000))
    assert core.scoped_sum(range(50000)) == sum(range(50000))


def test_scope_invalidation_and_capture(core):
    with pytest.raises(ReferenceError, match="expired scope"):
        core.stale_after_reuse()
    with pytest.raises(ReferenceError, match="expired Fibrin checkpoint"):
        core.expired_mark()
    original = OSError("iteration failed")

    def fail():
        yield from range(5000)
        raise original

    for convert in [core.sum_input, core.scoped_sum]:
        with pytest.raises(OSError) as exc:
            convert(fail())
        assert exc.value is original


def test_argument_scope_and_return_ownership(core):
    class Item:
        pass

    # Cross the inline slot limit and rewind both input and temporary slots.
    value = core.scoped_input(Item())
    ref = weakref.ref(value)
    assert core.echo(value) is core.scoped_input(value) is value
    with pytest.raises(ReferenceError, match="expired scope"):
        core.scoped_input(value, stale=True)
    del value
    gc.collect()
    assert ref() is None


def test_escaping_values_stay_pinned(core):
    items = [object() for _ in range(10000)]
    assert core.pinned_group(iter(items)) == items
    assert core.kept_item(items) is items[0]
    errors = {"a": [ValueError("a"), None], "b": [OSError("b")]}
    assert core.pinned_mapping(errors) == errors
    assert core.count_buffers([b"a", None, bytearray(4)]) == 5
    assert core.count_buffers(bytes(i) for i in range(100)) == sum(range(100))


def test_pinned_leaves_release_temporary_rows(core):
    class Index:
        def __index__(self):
            return 5

    values = [object() for _ in range(10000)]

    def rows():
        for obj in values:
            number = Index()
            ref = weakref.ref(number)
            yield number, obj
            del number
            assert ref() is None

    assert core.pinned_rows(rows()) == [(5, obj) for obj in values]


def test_trace_through_private_and_hidden_structs(core):
    assert not hasattr(core, "Inner")
    assert not hasattr(core, "Layer")
    data = []
    instance = core.Outer(data)
    assert instance.get() is data
    data.append(instance)
    ref = weakref.ref(instance)
    del data, instance
    gc.collect()
    assert ref() is None


@pytest.mark.parametrize("kind", ["error", "value", "cell"])
def test_error_branches_and_hidden_enums_retain_cycles(core, kind):
    assert not hasattr(core, "Cache")
    value = ValueError("inside a result")
    instance = core.HeldCell(value) if kind == "cell" else core.Cached(value, kind == "error")
    value.parent = instance
    assert instance.get() is value
    ref = weakref.ref(instance)
    del value, instance
    gc.collect()
    assert ref() is None


def test_nested_callback_continues_after_interleaved_stack_is_rejected(core):
    pytest.importorskip("greenlet")
    script = textwrap.dedent(
        """
        import gc
        import sys
        import weakref
        sys.path.insert(0, sys.argv[1])
        import fibrin_probe as core

        def late(n):
            import greenlet
            assert greenlet.greenlet(intruder).switch() == "guarded"
            return core.add(n, 1)

        def intruder():
            try:
                core.dispatch(lambda x: main.switch(x), 99)
            except RuntimeError as exc:
                assert "suspended" in str(exc)
                return "guarded"
            raise AssertionError("overlapping stack entered Blood")

        assert core.dispatch(late, 15) == 16
        import greenlet
        main = greenlet.getcurrent()

        def callback(n):
            assert core.add(n, 1) == n + 1
            assert main.switch(n) == 5
            try:
                core.Number(8).divide(0)
            except ZeroDivisionError:
                pass
            else:
                raise AssertionError("missing trap")
            return core.dispatch(lambda x: x + 1, n)

        for i in range(100):
            first = greenlet.greenlet(lambda: core.dispatch(callback, i))
            second = greenlet.greenlet(intruder)
            assert first.switch() == i
            assert second.switch() == "guarded"
            assert first.switch(5) == i + 1

            # Enter the extension directly, with no Python caller frame.
            first = greenlet.greenlet(core.dispatch)
            second = greenlet.greenlet(core.dispatch)
            assert first.switch(callback, i) == i
            try:
                second.switch(callback, i + 1)
            except RuntimeError as exc:
                assert "suspended" in str(exc)
            else:
                raise AssertionError("overlapping native entry")
            assert first.switch(5) == i + 1

        first = greenlet.greenlet(core.dispatch)
        assert first.switch(callback, 10) == 10
        gone = weakref.ref(first)
        del first
        gc.collect()
        assert gone() is None
        assert core.add(4) == 5
        """
    )
    subprocess.run(
        [sys.executable, "-I", "-X", "dev", "-c", script, str(Path(core.__file__).parent)],
        check=True,
        timeout=30,
    )

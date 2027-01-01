"""Exercise real CPython threads and Python 3.14's public interpreter API."""

import gc
import importlib.util
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

import pytest

from fibrin.compiler import build_dir
from fibrin.project import Project
from fibrin.toolchain import Target


def test_conflicting_update_is_rejected(core):
    started, release = threading.Event(), threading.Event()
    counter = core.Counter()

    def hold_borrow():
        started.set()
        assert release.wait(timeout=10)
        return 41

    with ThreadPoolExecutor(max_workers=1) as pool:
        result = pool.submit(counter.reenter, hold_borrow)
        try:
            assert started.wait(timeout=10)
            with pytest.raises(RuntimeError, match="already borrowed"):
                counter.increment()
        finally:
            release.set()
        assert result.result(timeout=10) == 41
    assert counter.increment() == 2


def test_shared_reads_do_not_exclude_other_readers(core):
    series = core.Series(100000, 3)
    barrier = threading.Barrier(4, timeout=10)

    def read():
        assert series.with_reader(barrier.wait) == 100000
        for _ in range(250):
            assert len(series) == 100000 and series[42] == 3
        assert series.sum() == 300000
        assert core.combined_length(series, series) == 200000
        with pytest.raises(IndexError, match="outside series"):
            series[len(series)]

    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = [pool.submit(read) for _ in range(4)]
        for task in futures:
            task.result(timeout=15)


def test_read_callback_can_reenter_and_update_a_new_version(core):
    def factorial(n):
        return n * event(n - 1) if n else 1

    event = core.Event(factorial)
    assert event(6) == 720

    first = object()
    second = object()
    history = core.History([first] * 64)

    def update():
        assert len(history) == 64
        history.replace(second)
        assert len(history) == 1

    assert history.last_after(update) is first
    assert history.last_after(lambda: None) is second


def test_arguments_share_snapshots_and_keep_older_references(core):
    first, second = object(), object()
    a = core.History([first])
    b = core.History([second])

    def change_both():
        a.replace(None)
        b.replace(None)
        gc.collect()

    assert core.last_pair_after(a, b, change_both) == (first, second)
    a.copy_last(a)
    assert len(a) == 2
    b.replace(second)
    a.copy_last(b)
    assert a.last_after(lambda: None) is second
    with pytest.raises(IndexError, match="no last item"):
        a.copy_last(core.History([]))
    assert len(a) == 3

    left, right = core.Series(512), core.Series(3)
    assert left.append_length(right, [1, 2]) == [1, 2, 515]
    assert core.Series.with_length(left) == (core.Series, 512)
    with pytest.raises(TypeError):
        core.combined_length(left, a)
    with pytest.raises(TypeError):
        left.append_length(right, ["bad"])
    assert core.combined_length(left, right) == 515


def test_parallel_call_frames(core):
    """Contending receivers either commit once or report a borrow error."""
    threads = 4
    barrier = threading.Barrier(threads)
    shared = core.Counter()
    cell = core.Cell(None)

    def worker(index):
        committed = []
        event = core.Event(lambda n: n + index)
        barrier.wait(timeout=10)
        for n in range(500):
            assert event(n) == n + index == core.add(n, right=index)
            assert core.collect(1, 2, scale=2, other=index) == 2 * (3 + index)
            local = core.Cell((index, n))
            assert core.copy_cell(local).value is local.value
            try:
                committed.append(shared.increment())
                old = cell.replace(local)
            except RuntimeError as exc:
                assert "already borrowed" in str(exc)
            else:
                assert old is None or isinstance(old, core.Cell)
            if n % 125 == 0:
                gc.get_referents(cell)
                with pytest.raises(ZeroDivisionError):
                    core.Number(n).divide(0)
        return committed

    with ThreadPoolExecutor(max_workers=threads) as pool:
        results = list(pool.map(worker, range(threads)))
    assert shared.value > 0
    assert sorted(n for group in results for n in group) == list(range(1, shared.value + 1))
    assert core.add(4) == 5


def test_free_threaded_import(core):
    if Target.detect().free_threaded:
        assert not sys._is_gil_enabled()


def test_concurrent_method_name_collisions(core):
    class Target:
        def __getattr__(self, key):
            return lambda: key

    target = Target()
    barrier = threading.Barrier(4)

    def worker(index):
        name = f"method_{index}_name"
        barrier.wait(timeout=10)
        for _ in range(1000):
            assert core.call_named(target, name, []) == name

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(worker, range(4)))


@pytest.mark.skipif(sys.version_info < (3, 14), reason="requires concurrent.interpreters")
def test_nested_exceptions_are_interpreter_local():
    from concurrent import interpreters

    target = Target.detect()
    project = Project.load(Path(__file__).parent / "fixtures/errors")
    if not target.free_threaded:
        project = replace(project, abi3="3.12")
    with build_dir(project, release=False) as build:
        artifact = build.compile(target)
        children = []
        try:
            for index in range(2):
                child = interpreters.create()
                children.append(child)
                child.exec(
                    f"""
import sys
sys.path.insert(0, {str(artifact.extension.parent)!r})
import fibrin_errors as m
assert not hasattr(m.LookupIssue.Index, 'marker')
m.LookupIssue.Index.marker = {index}
"""
                )
            for index, child in enumerate(children):
                child.exec(
                    f"""
try:
    m.lookup(2)
except m.LookupIssue.Index as e:
    assert e.marker == {index} and e.value == 2
    assert m.matches(e, "LookupIssue.Index")
else:
    raise AssertionError('missing nested exception')
"""
                )
        finally:
            for child in children:
                child.close()


@pytest.mark.skipif(sys.version_info < (3, 14), reason="requires concurrent.interpreters")
def test_interpreter_local_types_and_exceptions(core):
    from concurrent import interpreters

    target = Target.detect()
    project = Project.load(Path(__file__).parent / "fixtures/core")
    # The stable-ABI slot for per-interpreter GIL support requires 3.12.
    if not target.free_threaded:
        project = replace(project, abi3="3.12")
    with build_dir(project, release=False) as build:
        artifact = build.compile(target)
        children = []
        try:
            for _ in range(3):
                children.append(interpreters.create())

            def exercise(item):
                index, child = item
                child.exec(
                    f"""
import sys
sys.path.insert(0, {str(artifact.extension.parent)!r})
import fibrin_probe as m
assert not hasattr(m.Cell, 'marker')
m.Cell.marker = {index}
m.DomainError.marker = {index}
m.ANSWER = {index}
c = m.Counter({index})
event = m.Event(lambda n: n + m.ANSWER)
for _ in range(100):
    assert event(c.increment()) == c.value + {index}
    try:
        m.checked(0)
    except m.DomainError as exc:
        assert exc.marker == {index}
    else:
        raise AssertionError('missing exception')
"""
                )

            with ThreadPoolExecutor(max_workers=3) as pool:
                list(pool.map(exercise, enumerate(children)))
            for index, child in enumerate(children):
                child.exec(f"assert m.Cell.marker == {index} and c.value == 100 + {index}")

            # Use the same extension image inside and outside the callback.
            # The default fixture targets 3.11 and cannot opt into isolated
            # interpreters, so load this build in the parent as well.
            spec = importlib.util.spec_from_file_location("fibrin_probe", artifact.extension)
            parent = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(parent)

            def run(value):
                children[0].exec(
                    f"assert m.dispatch(lambda x: m.add(x, 2), {value}) == {value + 2}"
                )
                return parent.add(value, 1)

            assert parent.dispatch(run, 3) == 4
        finally:
            for child in children:
                child.close()
    assert core.ANSWER == 42
    assert not hasattr(core.Cell, "marker")

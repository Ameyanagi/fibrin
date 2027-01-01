"""Run a seeded lifetime and concurrency stress test on an extracted core wheel."""

from __future__ import annotations

import argparse
import faulthandler
import gc
import importlib
import os
import pickle
import random
import sys
import sysconfig
import time
import weakref
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


class Owner:
    pass


def check_immortal_references(m):
    # A wheel built with Python 3.11 headers must use the running Python's
    # refcount operations, including when it returns a borrowed singleton.
    if sys.version_info < (3, 12):
        return

    def counts():
        return tuple(sys.getrefcount(obj) for obj in (None, True, (), 42))

    before = counts()
    for _ in range(100):
        assert m.echo(None) is None
        assert m.Cell(True).value is True
        assert m.call_named([42], "pop", []) == 42
    after = counts()
    assert before == after, (before, after)


def exercise(m, seed, size, counter, shared):
    rng = random.Random(seed)
    owners = []
    refs = []
    commits = []
    for i in range(size):
        n = rng.randrange(-(2**30), 2**30)
        owner = Owner()
        refs.append(weakref.ref(owner))
        callback = m.Event(lambda x, node=owner: (node, x))
        owner.cell = m.Cell(owner)
        owner.cell.event = callback
        assert owner.cell.event(n) == (owner, n)
        assert m.copy_cell(owner.cell).value is owner
        if owners:
            owner.link = rng.choice(owners)
        owners.append(owner)
        error = KeyError(n)
        error.owner = owner
        owner.envelope = m.Envelope(
            m.Message.Tag(owner),
            [m.Message.Many([owner, callback]), m.Message.Failure(error)],
        )
        assert owner.envelope.message.value is owner
        assert owner.envelope.history[0].item0[1] is callback
        assert owner.envelope.history[1].error is error
        point = m.Message.Move(n, i)
        assert point.shifted() == m.Message.Move(n + 1, i + 1)
        if i % 17 == 0:
            assert pickle.loads(pickle.dumps(point)) == point
            packet = rng.randbytes(rng.randrange(256))
            assert m.Message.Payload(packet).value == packet
            assert m.binary(memoryview(packet)) == packet
        if i % 23 == 0:
            value = m.Number(n)
            try:
                value.divide(0)
            except ZeroDivisionError:
                assert value.n == n
            else:
                raise AssertionError("missing arithmetic exception")
            try:
                m.Failure(error, []).reraise()
            except KeyError as caught:
                assert caught is error
            else:
                raise AssertionError("lost Python exception")
        assert m.add(n, i) == n + i
        try:
            commits.append(counter.increment())
            previous = shared.replace(owner)
        except RuntimeError as exc:
            if "already borrowed" not in str(exc):
                raise
        else:
            assert previous is None or isinstance(previous, Owner)
        if rng.randrange(200) == 0:
            gc.collect(0)
            gc.get_referents(shared)
    return refs, commits


def run_batch(m, pool, workers, size, seed):
    counter = m.Counter()
    shared = m.Cell(None)
    tasks = [
        pool.submit(exercise, m, seed + offset, size, counter, shared) for offset in range(workers)
    ]
    batches = [task.result() for task in tasks]
    shared.value = None
    commits = sorted(n for _, group in batches for n in group)
    assert counter.value > 0
    assert commits == list(range(1, counter.value + 1))
    return [ref for group, _ in batches for ref in group], len(commits)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="unpacked fibrin_probe wheel")
    parser.add_argument("--seed", type=int, default=219)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--batch", type=int, default=500)
    parser.add_argument("--seconds", type=float, default=10)
    args = parser.parse_args()
    if not __debug__ or min(args.workers, args.batch, args.seconds) <= 0:
        parser.error("enable assertions and use positive workers, batch size, and duration")
    directory = args.directory.resolve(strict=True)
    sys.path.insert(0, os.fspath(directory))
    m = importlib.import_module("fibrin_probe")
    assert Path(m.__file__).resolve().parent == directory
    if sysconfig.get_config_var("Py_GIL_DISABLED"):
        assert not sys._is_gil_enabled()
    faulthandler.enable()
    check_immortal_references(m)
    start = last = time.monotonic()
    seed = args.seed
    total = committed = 0
    print(f"Testing {m.__file__} on {sys.version}, seed={seed}", flush=True)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        while time.monotonic() - start < args.seconds:
            faulthandler.dump_traceback_later(120, exit=True)
            try:
                refs, updates = run_batch(m, pool, args.workers, args.batch, seed)
                gc.collect()
                live = sum(ref() is not None for ref in refs)
                assert not live, f"{live} owners survived gc.collect()"
            except Exception:
                print(f"Failed with batch seed {seed}", file=sys.stderr)
                raise
            finally:
                faulthandler.cancel_dump_traceback_later()
            total += len(refs)
            committed += updates
            seed += args.workers
            del refs
            now = time.monotonic()
            if now - last >= 60:
                print(
                    f"{now - start:.0f}s graphs={total} updates={committed} "
                    f"blocks={sys.getallocatedblocks()} next_seed={seed}",
                    flush=True,
                )
                last = now
    print(
        f"Passed {total} graphs and {committed} committed updates in {time.monotonic() - start:.2f}s"
    )


if __name__ == "__main__":
    main()

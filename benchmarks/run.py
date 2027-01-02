"""Measure release wheels in isolated interpreters. Run from the repository root."""

from __future__ import annotations

import argparse
import datetime
import itertools
import json
import platform
import statistics
import subprocess
import sys
import tempfile
import timeit
import zipfile
from array import array
from pathlib import Path

HERE = Path(__file__).resolve().parent
ARRAYS = HERE.parent / "tests/fixtures/arrays"
REPEATS = 7
MILLION = 1_000_000


def measure(expression, **values):
    """Median ns per call. Use short adaptive samples even for very slow baselines."""
    timer = timeit.Timer(expression, globals=values)
    n = 1
    while True:
        elapsed = timer.timeit(n)
        if elapsed >= 0.01 or n == MILLION:
            break
        n = min(MILLION, n * 10)
    count = max(1, min(MILLION, int(n * 0.03 / max(elapsed, 1e-9))))
    return round(statistics.median(timer.repeat(REPEATS, count)) * 1e9 / count, 1)


def timings(arrays):
    import fibrin_bench as m

    data = list(range(20_000))
    s = m.Series(2 * MILLION)
    d = {"key": 42}
    value = object()
    h = m.History(itertools.repeat(value, MILLION))
    assert m.increment(value=1000) == 1001
    assert m.invoke(d.get, "key") == m.invoke_method(d, "key") == 42
    assert m.count(data) == len(data) and m.integers(data) == data
    assert s[12] == 42 and m.length(s) == 2 * MILLION
    assert m.combined(s, s) == 4 * MILLION and s.compare(s)
    assert h.last() is value and m.last_pair(h, m.History([None])) == (value, None)
    results = {
        "positional": measure("m.increment(1000)", m=m),
        "keyword": measure("m.increment(value=1000)", m=m),
        "callback": measure("m.invoke(cb, 'key')", m=m, cb=d.get),
        "method": measure("m.invoke_method(d, 'key')", m=m, d=d),
        "input_20k": measure("m.count(data)", m=m, data=data),
        "roundtrip_20k": measure("m.integers(data)", m=m, data=data),
        "index_2m": measure("s[12]", s=s),
        "length_2m": measure("m.length(s)", m=m, s=s),
        "two_arguments_2m": measure("m.combined(s, s)", m=m, s=s),
        "compare_2m": measure("s.compare(s)", s=s),
        "history_last_1m": measure("h.last()", h=h),
    }
    # A pre-existing comparison wheel may predate the error cases.
    if hasattr(m, "checked_first"):
        for name, fn, ok, bad in [
            ("fails", m.checked, 7, -1),
            ("result", m.checked_result, 7, -1),
            ("kernel", m.checked_first, array("q", [7]), array("q", [-1])),
        ]:
            assert fn(ok) == 7
            try:
                fn(bad)
            except m.InputError as error:
                assert error.args == ("negative input",)
                if hasattr(m.InputError, "code"):
                    assert error.code == -1
            else:
                raise AssertionError("missing benchmark error")
            results[f"{name}_success"] = measure("fn(ok)", fn=fn, ok=ok)
            results[f"{name}_raise"] = measure(
                "try: fn(bad)\nexcept error: pass", fn=fn, bad=bad, error=m.InputError
            )
    if hasattr(m, "Clip"):
        for size in (960, 96_000, MILLION):
            combined = m.Clip(size)
            cursor = m.Cursor(0)
            samples = m.Series(size)
            assert combined.read_next() == cursor.read_next(samples) == 42
            assert combined.cursor == cursor.position == 1
            results[f"snapshot_{size}"] = measure("c.read_next()", c=combined)
            results[f"split_{size}"] = measure("c.read_next(s)", c=cursor, s=samples)
    if arrays:
        import fibrin_arrays as a
        import numpy as np

        if hasattr(m, "gain"):
            for dtype, direct in [("f4", m.gain32), ("f8", m.gain64)]:
                for size in (16, 960, MILLION):
                    block = np.ones((size // 2, 2), dtype=dtype)
                    m.gain(block, -1.0)
                    assert np.all(block == -1.0)
                    direct(block, -1.0)
                    assert np.all(block == 1.0)
                    for label, fn in [("direct", direct), ("dispatch", m.gain)]:
                        results[f"{label}_{dtype}_{size}"] = measure("fn(x, -1.0)", fn=fn, x=block)
                    if dtype == "f4":
                        results[f"numpy_f4_{size}"] = measure(
                            "mul(x, -1.0, out=x)", mul=np.multiply, x=block
                        )
                        results[f"convert_f4_{size}"] = measure(
                            "y[:] = x; fn(y, -1.0); x[:] = y",
                            x=block,
                            y=np.empty_like(block, dtype="f8"),
                            fn=m.gain64,
                        )

        x = np.ones(MILLION, dtype=np.float64)
        assert np.all(a.scaled(x, 2.0) == 2.0) and x[0] == 1.0
        a.scale_in_place(x, 2.0)
        assert np.all(x == 2.0)
        results["owned_1m"] = measure("a.scaled(x, 1.0)", a=a, x=x)
        results["borrowed_1m"] = measure("a.scale_in_place(x, 1.0)", a=a, x=x)
        results["borrowed_16"] = measure("a.scale_in_place(x, 1.0)", a=a, x=x[:16])
        if hasattr(a, "amplify_into"):
            stereo = x.reshape(-1, 2)
            dest = np.empty_like(stereo)
            assert a.amplify_into(stereo, 2.0, out=dest) is dest
            assert np.all(dest == 4.0) and np.all(stereo == 2.0)
            assert a.read_matrix(stereo[::-1], 10, 1) == 2.0
            results["borrowed_nd_1m"] = measure("a.amplify(x, 1.0)", a=a, x=stereo)
            results["allocate_out_1m"] = measure("a.amplify_into(x, 1.0)", a=a, x=stereo)
            results["reuse_out_1m"] = measure(
                "a.amplify_into(x, 1.0, out=y)", a=a, x=stereo, y=dest
            )
            results["strided_read"] = measure("a.read_matrix(x, 10, 1)", a=a, x=stereo[::-1])
    return results


def peak_mib():
    if sys.platform == "win32":
        import ctypes

        class Counters(ctypes.Structure):
            _fields_ = [
                ("size", ctypes.c_uint32),
                ("faults", ctypes.c_uint32),
                ("peak", ctypes.c_size_t),
                ("other", ctypes.c_size_t * 7),
            ]

        counters = Counters()
        counters.size = ctypes.sizeof(counters)
        info = ctypes.windll.kernel32.K32GetProcessMemoryInfo
        if not info(ctypes.c_void_p(-1), ctypes.byref(counters), counters.size):
            raise ctypes.WinError()
        return counters.peak / (1024**2)
    import resource

    if sys.platform == "linux":
        # /proc reports this interpreter's high-water mark since exec().
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith("VmHWM:"):
                return int(line.split()[1]) / 1024
    units = 1024**2 if sys.platform == "darwin" else 1024
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / units


def peak_growth(case):
    """Run one operation per process so unrelated peaks cannot mask allocations."""
    import fibrin_bench as m

    obj = object()
    if case == "snapshot_1m":
        combined = m.Clip(MILLION)
        before = peak_mib()
        assert combined.read_next() == 42 and combined.cursor == 1
    elif case == "split_1m":
        samples, cursor = m.Series(MILLION), m.Cursor(0)
        before = peak_mib()
        assert cursor.read_next(samples) == 42 and cursor.position == 1
    elif case in {"dispatch_f4_1m", "dispatch_f8_1m"}:
        import numpy as np

        x = np.ones((MILLION // 2, 2), dtype=case.split("_")[1])
        before = peak_mib()
        assert m.gain(x, 2.0) is None and x[-1, 1] == 2.0
    elif case in {"borrowed_nd_1m", "reuse_out_1m", "allocate_out_1m"}:
        import fibrin_arrays as a
        import numpy as np

        x = np.ones((MILLION // 2, 2), dtype=np.float64)
        # Fault in every page of caller-owned storage before taking the peak.
        dest = np.ones_like(x) if case == "reuse_out_1m" else None
        before = peak_mib()
        if case == "borrowed_nd_1m":
            assert a.amplify(x, 2.0) is None and x[-1, 1] == 2.0
        else:
            y = a.amplify_into(x, 2.0, out=dest)
            assert y[-1, 1] == 2.0 and x[-1, 1] == 1.0
            assert dest is None or y is dest
    elif case in {"owned_1m", "borrowed_1m"}:
        import fibrin_arrays as a
        import numpy as np

        x = np.ones(MILLION, dtype=np.float64)
        scale = a.scaled if case == "owned_1m" else a.scale_in_place
        before = peak_mib()
        y = scale(x, 2.0)
        if case == "owned_1m":
            assert y[0] == 2.0 and x[0] == 1.0
        else:
            assert y is None and x[0] == 2.0
    elif case == "dates_450k":
        date = datetime.date(2024, 2, 29)
        before = peak_mib()
        dates = m.dates(itertools.repeat(date, 450_000))
        assert len(dates) == 450_000 and dates[-1] == date
    elif case == "integer_range_2m":
        before = peak_mib()
        assert m.count(range(2 * MILLION)) == 2 * MILLION
    elif case == "history_1m":
        before = peak_mib()
        h = m.History(itertools.repeat(obj, MILLION))
        assert h.last() is obj
    else:
        fn, value = (m.objects, obj) if case == "objects_1m" else (m.pairs, (42, obj))
        before = peak_mib()
        assert fn(itertools.repeat(value, MILLION)) == MILLION
    return round(peak_mib() - before, 1)


def unpack(project, wheel, root):
    if wheel is None:
        out = root / project.name
        subprocess.run(
            [
                sys.executable,
                "-m",
                "fibrin",
                "build",
                str(project),
                "-r",
                "--offline",
                "-o",
                str(out),
            ],
            stdout=sys.stderr,
            check=True,
        )
        (wheel,) = out.glob("*.whl")
    with zipfile.ZipFile(wheel) as archive:
        archive.extractall(root)


def worker(root, case):
    cmd = [sys.executable, "-I", str(Path(__file__).resolve()), "--worker", str(root), case]
    return json.loads(subprocess.check_output(cmd))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wheel", type=Path, help="use an existing fibrin_bench wheel")
    parser.add_argument("--arrays", action="store_true", help="include NumPy array kernels")
    parser.add_argument("--arrays-wheel", type=Path, help="use an existing fibrin_arrays wheel")
    parser.add_argument("--json", action="store_true", help="print machine-readable results")
    args = parser.parse_args()
    arrays = args.arrays or args.arrays_wheel is not None
    cases = ["integer_range_2m", "dates_450k", "objects_1m", "pairs_1m", "history_1m"]
    with tempfile.TemporaryDirectory(prefix="fibrin-bench-") as tmp:
        root = Path(tmp)
        unpack(HERE, args.wheel, root)
        if arrays:
            unpack(ARRAYS, args.arrays_wheel, root)
            cases += ["owned_1m", "borrowed_1m"]
        times = worker(root, "timings+arrays" if arrays else "timings")
        if "snapshot_1000000" in times:
            cases += ["snapshot_1m", "split_1m"]
        if "dispatch_f4_1000000" in times:
            cases += ["dispatch_f4_1m", "dispatch_f8_1m"]
        if "borrowed_nd_1m" in times:
            cases += ["borrowed_nd_1m", "reuse_out_1m", "allocate_out_1m"]
        memory = {case: worker(root, case) for case in cases}
    host = (
        f"{platform.python_implementation()} {platform.python_version()} on {platform.platform()}"
    )
    if args.json:
        print(json.dumps({"host": host, "median_ns": times, "peak_growth_mib": memory}, indent=2))
    else:
        print(host)
        for name, ns in times.items():
            print(f"{name:20} {ns:14,.1f} ns/call")
        for name, mib in memory.items():
            print(f"{name:20} {mib:14,.1f} MiB peak growth")


if __name__ == "__main__":
    if sys.argv[1:2] == ["--worker"]:
        sys.path.insert(0, sys.argv[2])
        case = sys.argv[3]
        result = (
            timings(case == "timings+arrays") if case.startswith("timings") else peak_growth(case)
        )
        print(json.dumps(result))
    else:
        main()

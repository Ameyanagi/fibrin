"""Run the same benchmark driver against two installed sets of release wheels."""

from __future__ import annotations

import argparse
import json
import math
import statistics
import subprocess
import sys
from pathlib import Path

RUNNER = Path(__file__).with_name("run.py")
SIZES = (16, 960, 1_000_000)
DISPATCH = [(dtype, size) for dtype in ("f4", "f8") for size in SIZES]
KERNELS = {f"{path}_{dtype}_{size}" for dtype, size in DISPATCH for path in ("direct", "dispatch")}
KERNELS |= {f"{path}_f4_{size}" for path in ("convert", "numpy") for size in SIZES}
SNAPSHOTS = {
    f"{path}_{size}" for path in ("snapshot", "split") for size in (960, 96_000, 1_000_000)
}
BULK = {
    "input_20k",
    "roundtrip_20k",
    "owned_1m",
    "borrowed_1m",
    "borrowed_nd_1m",
    "allocate_out_1m",
    "reuse_out_1m",
}
# Additional MiB, after touching the caller's input/output pages. A full copy
# of a million doubles alone costs 7.63 MiB.
MEMORY_LIMITS = {
    "integer_range_2m": 36,
    "dates_450k": 52,
    "objects_1m": 40,
    "pairs_1m": 52,
    "history_1m": 80,
    "snapshot_1m": 16,
    "split_1m": 4,
    "dispatch_f4_1m": 2,
    "dispatch_f8_1m": 4,
    "owned_1m": 36,
    "borrowed_1m": 4,
    "borrowed_nd_1m": 4,
    "allocate_out_1m": 14,
    "reuse_out_1m": 4,
}


def measure(directory: Path) -> dict:
    def find(project):
        matches = list(directory.glob(project + "-*.whl"))
        if len(matches) != 1:
            raise SystemExit(f"expected one {project} wheel in {directory}")
        return str(matches[0])

    return json.loads(
        subprocess.check_output(
            [
                sys.executable,
                "-I",
                str(RUNNER),
                "--json",
                "--wheel",
                find("fibrin_bench"),
                "--arrays-wheel",
                find("fibrin_arrays"),
            ]
        )
    )


def summarize(base: list[dict], head: list[dict]) -> tuple[str, list[str]]:
    if not head or (base and len(base) != len(head)):
        raise ValueError("expected comparable benchmark rounds")
    if len({r["host"] for r in base + head}) != 1:
        raise ValueError("run both versions on the same host and Python")
    errors = []
    lines = [
        "## Fibrin benchmarks",
        "",
        head[0]["host"],
        "",
        f"Median of {len(head)} runs per build. Times include Python dispatch and conversion.",
        "",
        "| Operation | Base ns/call | Head ns/call | Head / base | Limit |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]

    def values(runs, key, name):
        sample = [r[key][name] for r in runs if name in r[key]]
        if len(sample) != len(runs) or not all(
            math.isfinite(x) and (x > 0 if key == "median_ns" else x >= 0) for x in sample
        ):
            raise ValueError(f"missing or invalid {name} result")
        return sample

    names = set(head[0]["median_ns"])
    required = BULK | KERNELS | SNAPSHOTS | {"positional", "keyword", "borrowed_16", "strided_read"}
    if base:
        required.update(base[0]["median_ns"])
    if missing := required - names:
        raise ValueError(f"missing benchmark operations: {sorted(missing)}")
    for name in sorted(names):
        current = values(head, "median_ns", name)
        limit = 1.5 if name in BULK else 2.0
        baseline = ratio = "—"
        if base and name in base[0]["median_ns"]:
            previous = values(base, "median_ns", name)
            factor = statistics.median(h / b for b, h in zip(previous, current, strict=True))
            if factor > limit:
                errors.append(f"{name} took {factor:.2f}x as long (limit {limit:.1f}x)")
            baseline = f"{statistics.median(previous):,.1f}"
            ratio = f"{factor:.2f}x"
        lines.append(
            f"| {name} | {baseline} | {statistics.median(current):,.1f} | {ratio} | {limit:.1f}x |"
        )
    lines += [
        "",
        "| Head kernel | Elements | Direct ns | Dispatch ns | Paired difference ns |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for dtype, size in DISPATCH:
        direct = values(head, "median_ns", f"direct_{dtype}_{size}")
        dispatched = values(head, "median_ns", f"dispatch_{dtype}_{size}")
        delta = statistics.median(d - t for d, t in zip(dispatched, direct, strict=True))
        precision = "float32" if dtype == "f4" else "float64"
        lines.append(
            f"| {precision} | {size:,} | {statistics.median(direct):,.1f} | "
            f"{statistics.median(dispatched):,.1f} | {delta:+,.1f} |"
        )
    lines += ["", "| Peak growth | Head MiB | Limit MiB |", "| --- | ---: | ---: |"]
    for name, limit_mib in MEMORY_LIMITS.items():
        measured = statistics.median(values(head, "peak_growth_mib", name))
        if measured > limit_mib:
            errors.append(f"{name} used {measured:.1f} MiB (limit {limit_mib} MiB)")
        lines.append(f"| {name} | {measured:.1f} | {limit_mib} |")
    if errors:
        lines += ["", "### Regressions", "", *["- " + message for message in errors]]
    return "\n".join(lines) + "\n", errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--base", type=Path, help="directory with baseline benchmark and array wheels"
    )
    parser.add_argument("--head", type=Path, required=True, help="directory with candidate wheels")
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--output", type=Path, help="save all raw results as JSON")
    parser.add_argument("--summary", type=Path, help="append the Markdown report to this file")
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("--rounds must be positive")
    versions = {"head": args.head}
    if args.base:
        versions["base"] = args.base
    results = {"head": [], "base": []}
    for index in range(args.rounds):
        order = list(versions)
        if index % 2 == 0:
            order.reverse()
        for name in order:
            print(f"Running {name} ({index + 1}/{args.rounds})", file=sys.stderr, flush=True)
            results[name].append(measure(versions[name]))
    if args.output:
        args.output.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    report, errors = summarize(results["base"], results["head"])
    print(report)
    if args.summary:
        with args.summary.open("a", encoding="utf-8") as summary:
            summary.write(report)
    return int(bool(errors))


if __name__ == "__main__":
    sys.exit(main())

"""Run differential tests against the native wheel and independent Blood exports."""

from __future__ import annotations

import sys
import zipfile
from dataclasses import asdict
from pathlib import Path

from ..compiler import Build
from ..errors import FibrinError
from ..model import Module
from ..toolchain import Target
from . import cases
from .compare import compare
from .oracle import compile_oracle
from .plan import FLOATS, Binding, plan
from .process import Worker


def _request(binding: Binding, data: dict) -> dict:
    raw = {"omit": data["omit"]}
    for i, p in enumerate(binding.args):
        keys = "a"
        if p.layout in ("layout", "view"):
            keys += "stoz"
        elif p.kind == "array":
            keys += "s"
        for prefix in keys:
            key = f"{prefix}{i}"
            raw[key] = data[key]
    return raw


def _display_value(element: str, raw: object) -> object:
    if isinstance(raw, list):
        return [_display_value(element, x) for x in raw]
    if element == "py.Complex" and isinstance(raw, dict):
        return complex(cases.from_bits(raw["real"], "f64"), cases.from_bits(raw["imag"], "f64"))
    if element in FLOATS and isinstance(raw, int):
        return cases.from_bits(raw, element)
    return raw


def _call(binding: Binding, data: dict) -> str:
    args = []
    for i, p in enumerate(binding.args):
        if data["omit"] and (p.default or p.implicit_none):
            continue
        if binding.fn.output_like >= 0 and i == len(binding.args) - 1 and data["allocate"]:
            continue
        value = repr(_display_value(p.element, data[f"a{i}"]))
        if f"s{i}" in data:
            value += f" (shape {data[f's{i}']})"
        args.append(p.name + "=" + value)
    return f"{binding.fn.name}({', '.join(args)})"


class _Run:
    def __init__(
        self, module: str, oracle: Worker, wheel: Worker, numpy: bool, index: int, binding: Binding
    ):
        self.b = binding
        self.module = module
        self.oracle = oracle
        self.wheel = wheel
        self.numpy = numpy
        self.index = index
        self.errors = 0
        self.probes = list(cases.conversion_checks(binding, numpy))
        fields: set[str] = set()
        for failure in binding.failures.values():
            if failure.symbol in ("std.sys.IoError", "std.os.Errno"):
                fields.update(("errno", "filename", "strerror"))
            if e := failure.exception:
                fields.update(d.name for d in e.details)
                for variant in e.variants:
                    fields.update(d.name for d in variant.details)
        self.options = {
            "mode": "call",
            "name": binding.fn.name,
            "args": [asdict(a) for a in binding.args],
            "result": asdict(binding.result),
            "output": len(binding.args) - 1 if binding.fn.output_like >= 0 else -1,
            "fields": sorted(fields),
        }

    def materialize(self, choices: list[int]) -> dict:
        return cases.case(self.b, choices, self.numpy)

    def discrepancy(self, choices: list[int], probe: int | None = None) -> str | None:
        data = self.materialize(choices)
        if probe is not None:
            position, operation, error = self.probes[probe]
            got = self.wheel.request(**self.options, case=data, probe=[position, operation])
            if got.get("problem"):
                return str(got["problem"])
            exc = got.get("error", {})
            if error not in exc.get("bases", []):
                return f"{operation} on {self.b.args[position].name} expected {error}, got {exc.get('name', 'success')}"
            return None
        expected = self.oracle.request(mode="call", index=self.index, input=_request(self.b, data))
        got = self.wheel.request(**self.options, case=data)
        if "trap" in expected:
            # A trapping native call can unwind without cleaning local state.
            self.oracle.close()
            self.wheel.close()
        if "error" in got:
            self.errors += 1
        return compare(self.b, expected, got, self.module)

    def check(self, choices: list[int], probe: int | None = None, *, replay: bool = False) -> None:
        best = choices
        try:
            issue = self.discrepancy(choices, probe)
            if not issue:
                return
            if not replay and probe is None:
                decisions: list[int] = []
                while len(decisions) < 128:
                    candidate = self.oracle.request(
                        mode="shrink", choices=choices, decisions=decisions
                    )
                    if candidate is None:
                        break
                    if candidate == best:
                        decisions.append(0)
                        continue
                    smaller = self.discrepancy(candidate)
                    if smaller:
                        issue, best = smaller, candidate
                    decisions.append(int(bool(smaller)))
        except FibrinError as exc:
            issue = str(exc)
        command = cases.token(self.b, best, probe, self.numpy)
        raise FibrinError(
            f"binding mismatch in {_call(self.b, self.materialize(best))}\n"
            f"{issue}\nReplay with fibrin verify --replay {command}"
        )


def _count(n: int, unit: str) -> str:
    return f"{n} {unit}" + ("" if n == 1 else "s")


def verify_bindings(
    build: Build,
    spec: Module,
    archive: Path,
    target: Target,
    selected: list[str],
    seed: int,
    trials: int,
    replay: str | None,
) -> None:
    if not 1 <= trials <= 10000 or not 0 <= seed <= cases.MAX:
        raise FibrinError("binding trials must be 1..10000 and the seed an unsigned 64-bit integer")
    saved = cases.decode(replay) if replay else None
    if saved:
        selected = [saved.name]
    checks, skipped = plan(build, spec, selected)
    tree = build.work / "bindings-wheel"
    with zipfile.ZipFile(archive) as wheel:
        wheel.extractall(tree)
    arrays = saved.numpy if saved else any(b.uses_numpy or b.buffers for b in checks)
    worker = Worker(target.executable, "wheel", str(tree), spec.name, "arrays" if arrays else "")
    oracle = None
    try:
        numpy = worker.request(mode="numpy")
        if saved and saved.numpy and not numpy:
            raise FibrinError("this binding replay requires NumPy in the target interpreter")
        if not numpy:
            for binding in checks:
                if binding.uses_numpy:
                    skipped.append(f"{binding.fn.name} (needs NumPy)")
            checks = [b for b in checks if not b.uses_numpy]
        if skipped:
            print(f"Bindings skipped {len(skipped)}: {', '.join(skipped)}", flush=True)
        if not checks or (selected and len(checks) < len(set(selected))):
            raise FibrinError(
                "install NumPy in the target interpreter to check the selected array bindings"
            )
        if saved and (
            saved.fingerprint != checks[0].fingerprint
            or len(saved.choices) > cases.width(checks[0])
        ):
            raise FibrinError("binding replay does not match the current function signature")
        library = compile_oracle(build, checks)
        oracle = Worker(sys.executable, "oracle", str(library))
        for index, b in enumerate(checks):
            check = _Run(spec.name, oracle, worker, numpy, index, b)
            if saved:
                if saved.probe is not None and (
                    saved.probe >= len(check.probes)
                    or saved.choices != [4, 0] + [1] * (cases.width(b) - 2)
                ):
                    raise FibrinError("invalid binding conversion replay")
                check.check(saved.choices, saved.probe, replay=True)
                print(f"Replayed {b.fn.name} successfully", flush=True)
                return
            for trial in range(trials):
                choices = (
                    cases.boundary(b, trial // 2)
                    if trial < 24 and trial % 2 == 0
                    else oracle.request(
                        mode="draw", seed=(seed + trial) & cases.MAX, width=cases.width(b)
                    )
                )
                check.check(choices)
            for probe in range(len(check.probes)):
                check.check([4, 0] + [1] * (cases.width(b) - 2), probe)
            print(
                f"  {b.fn.name} passed {_count(trials, 'case')} "
                f"({_count(check.errors, 'exception')}), {_count(len(check.probes), 'conversion check')}",
                flush=True,
            )
        print(
            f"Verified {_count(len(checks), 'binding')}, {len(skipped)} skipped, seed {seed}",
            flush=True,
        )
    finally:
        worker.close()
        if oracle:
            oracle.close()

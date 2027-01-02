"""Run differential tests against the native wheel and independent Blood exports."""

from __future__ import annotations

import json
import sys
import zipfile
from contextlib import ExitStack
from dataclasses import asdict
from pathlib import Path

from ..compiler import Build
from ..errors import FibrinError
from ..model import Module
from ..toolchain import Target
from ..verify_config import Verification
from . import cases, regressions
from .compare import compare
from .oracle import compile_oracle
from .plan import FLOATS, Binding, plan
from .process import Worker
from .regressions import Mismatch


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


def _result(b: Binding, reply: dict) -> str:
    if "trap" in reply:
        return f"trap {reply['trap']}"
    if "reply" in reply:
        raw = reply["reply"]
        if raw[0] == "error":
            return " ".join(v for v in raw[1:] if v)
        value = json.loads(raw[1])
    elif "error" in reply:
        err = reply["error"]
        return f"{err['name']}({err['message']!r})" + (f" {err['attrs']}" if err["attrs"] else "")
    elif "problem" in reply:
        return str(reply["problem"])
    else:
        value = reply["value"]
    return (
        repr(_display_value(b.result.element, value)) if b.result.kind != "array" else repr(value)
    )


class _Run:
    def __init__(
        self,
        module: str,
        oracle: Worker,
        wheel: Worker,
        numpy: bool,
        index: int,
        binding: Binding,
        config: Verification | None = None,
        reference: Worker | None = None,
    ):
        self.b = binding
        self.module = module
        self.oracle = oracle
        self.wheel = wheel
        self.numpy = numpy
        self.index = index
        self.errors = 0
        self.config = config
        self.reference = reference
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
        data = cases.case(self.b, choices, self.numpy, self.config)
        # Reference functions commonly use ndarray operations such as x *= gain.
        # Keep memoryview inputs in the separate direct conversion checks.
        if self.config and self.numpy:
            data["numpy"] = True
        return data

    def discrepancy(self, choices: list[int], probe: int | None = None) -> tuple[str, str] | None:
        data = self.materialize(choices)
        if probe is not None:
            position, operation, error = self.probes[probe]
            got = self.wheel.request(**self.options, case=data, probe=[position, operation])
            if got.get("problem"):
                return "binding", str(got["problem"])
            exc = got.get("error", {})
            if error not in exc.get("bases", []):
                return (
                    "binding",
                    f"{operation} on {self.b.args[position].name} expected {error}, got {exc.get('name', 'success')}",
                )
            return None
        expected = self.oracle.request(mode="call", index=self.index, input=_request(self.b, data))
        got = self.wheel.request(**self.options, case=data)
        if "trap" in expected:
            # A trapping native call can unwind without cleaning local state.
            self.oracle.close()
            self.wheel.close()
        if "error" in got:
            self.errors += 1
        if issue := compare(self.b, expected, got, self.module):
            return "binding", issue
        if self.reference and self.config:
            options = dict(self.options, name=self.config.symbol)
            result = self.reference.request(**options, case=data)
            if issue := compare(self.b, expected, result, None):
                return "reference", (
                    f"Python reference  {_result(self.b, result)}\n"
                    f"Direct Blood      {_result(self.b, expected)}\n"
                    f"Python wheel      {_result(self.b, got)}\n{issue}"
                )
        return None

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
                    accepted = smaller is not None and smaller[0] == issue[0]
                    if accepted and smaller:
                        issue, best = smaller, candidate
                    decisions.append(int(accepted))
        except FibrinError as exc:
            issue = ("reference" if self.reference else "binding", str(exc))
        command = cases.token(self.b, best, probe, self.numpy, self.config)
        raise Mismatch(issue[0], _call(self.b, self.materialize(best)), issue[1], command)

    def replay(self, saved: cases.Replay) -> None:
        if len(saved.choices) > cases.width(self.b):
            raise FibrinError("binding replay does not match the current function signature")
        if saved.probe is not None and (
            saved.probe >= len(self.probes)
            or saved.choices != [4, 0] + [1] * (cases.width(self.b) - 2)
        ):
            raise FibrinError("invalid binding conversion replay")
        self.check(saved.choices, saved.probe, replay=True)
        print(f"Replayed {self.b.fn.name} successfully", flush=True)

    def run(self, trials: int, seed: int) -> None:
        for trial in range(trials):
            choices = (
                cases.boundary(self.b, trial // 2)
                if trial < 24 and trial % 2 == 0
                else self.oracle.request(
                    mode="draw", seed=(seed + trial) & cases.MAX, width=cases.width(self.b)
                )
            )
            self.check(choices)
        if self.reference:
            print(
                f"  {self.b.fn.name} passed {_count(trials, 'Python reference case')}", flush=True
            )
            return
        for probe in range(len(self.probes)):
            self.check([4, 0] + [1] * (cases.width(self.b) - 2), probe)
        print(
            f"  {self.b.fn.name} passed {_count(trials, 'case')} "
            f"({_count(self.errors, 'exception')}), {_count(len(self.probes), 'conversion check')}",
            flush=True,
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
    save_failure: str | None = None,
) -> None:
    if not 1 <= trials <= 10000 or not 0 <= seed <= cases.MAX:
        raise FibrinError("binding trials must be 1..10000 and the seed an unsigned 64-bit integer")
    root = build.project.root
    destination = regressions.case_path(root, save_failure) if save_failure else None
    if destination and (destination.exists() or destination.is_symlink()):
        raise FibrinError(f"refusing to replace {destination}")
    if replay:
        saved = [
            regressions.load(regressions.case_path(root, replay))
            if replay.endswith(".json")
            else cases.decode(replay)
        ]
        selected = [saved[0].name]
    else:
        saved = regressions.saved_cases(root, selected)
    checks, skipped = plan(build, spec, selected)
    configs = {c.name: c for c in build.project.verify}
    tree = build.work / "bindings-wheel"
    with zipfile.ZipFile(archive) as wheel:
        wheel.extractall(tree)

    arrays = saved[0].numpy if replay else any(b.uses_numpy or b.buffers for b in checks)
    with ExitStack() as stack:

        def process(python: str, role: str, *args: str) -> Worker:
            worker = Worker(python, role, *args)
            stack.callback(worker.close)
            return worker

        worker = process(
            target.executable, "wheel", str(tree), spec.name, "arrays" if arrays else ""
        )
        numpy = worker.request(mode="numpy")
        if any(s.numpy for s in saved) and not numpy:
            raise FibrinError("this binding replay requires NumPy in the target interpreter")
        if not numpy:
            for binding in checks:
                if binding.uses_numpy:
                    skipped.append(f"{binding.fn.name} (needs NumPy)")
            checks = [b for b in checks if not b.uses_numpy]
        if skipped:
            print(f"Bindings skipped {len(skipped)}: {', '.join(skipped)}", flush=True)
        if not checks or (set(selected) - {b.fn.name for b in checks}):
            raise FibrinError(
                "install NumPy in the target interpreter to check the selected array bindings"
            )
        references: dict[str, Worker] = {}
        for b in checks:
            config = configs.get(b.fn.name)
            if not config or (replay and saved[0].prefix != cases.REFERENCE):
                continue
            cases.check_bounds(b, config)
            path = config.source(root)
            if not path.is_file():
                raise FibrinError(f"missing Python reference {config.reference}")
            if config.name not in references:
                references[config.name] = process(
                    target.executable,
                    "reference",
                    str(path),
                    config.symbol,
                    "arrays" if arrays else "",
                )
        library = compile_oracle(build, checks)
        oracle = process(sys.executable, "oracle", str(library))
        runs = {}
        for index, b in enumerate(checks):
            run = _Run(spec.name, oracle, worker, numpy, index, b)
            runs[(b.fn.name, cases.PREFIX, b.fingerprint)] = run
            if reference := references.get(b.fn.name):
                config = configs[b.fn.name]
                run = _Run(spec.name, oracle, worker, numpy, index, b, config, reference)
                runs[(b.fn.name, cases.REFERENCE, cases.fingerprint(b, config))] = run
        for item in saved:
            key = (item.name, item.prefix, item.fingerprint)
            if key not in runs:
                raise FibrinError(
                    f"{item.name} binding replay does not match the current function signature "
                    "or reference configuration"
                )
            run = runs[key]
            if item.numpy != run.numpy:
                run = _Run(
                    spec.name,
                    oracle,
                    worker,
                    item.numpy,
                    run.index,
                    run.b,
                    run.config,
                    run.reference,
                )
            run.replay(item)
        if replay:
            return
        try:
            for run in runs.values():
                run.run(trials, seed)
        except Mismatch as exc:
            if destination:
                try:
                    exc.save(destination)
                except OSError as failure:
                    raise FibrinError(
                        f"{exc}\nCould not save {destination}: {failure}"
                    ) from failure
                print(f"Saved regression case to {destination}", flush=True)
            raise
        print(
            f"Verified {_count(len(checks), 'binding')}, {len(skipped)} skipped, seed {seed}",
            flush=True,
        )

"""Run differential tests against the native wheel and independent Blood exports."""

from __future__ import annotations

import sys
import zipfile
from contextlib import ExitStack
from pathlib import Path

from ..compiler import Build
from ..errors import FibrinError
from ..model import Module
from ..toolchain import Target
from ..verify_config import Verification
from . import cases, regressions
from .compare import compare
from .invocation import call_text, count, oracle_input, outcome, shrink, wheel_options
from .oracle import compile_oracle
from .plan import Binding, plan
from .process import Worker
from .regressions import Mismatch
from .stateful import SequenceRun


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
        self.options = wheel_options(binding)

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
        expected = self.oracle.request(
            mode="call", index=self.index, input=oracle_input(self.b, data)
        )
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
                    f"Python reference  {outcome(self.b, result)}\n"
                    f"Direct Blood      {outcome(self.b, expected)}\n"
                    f"Python wheel      {outcome(self.b, got)}\n{issue}"
                )
        return None

    def check(self, choices: list[int], probe: int | None = None, *, replay: bool = False) -> None:
        best = choices
        try:
            issue = self.discrepancy(choices, probe)
            if not issue:
                return
            if not replay and probe is None:
                issue, best = shrink(self.oracle, choices, issue, self.discrepancy)
        except FibrinError as exc:
            issue = ("reference" if self.reference else "binding", str(exc))
        command = cases.token(self.b, best, probe, self.numpy, self.config)
        raise Mismatch(issue[0], call_text(self.b, self.materialize(best)), issue[1], command)

    def replay(self, saved: cases.Replay) -> None:
        if len(saved.choices) > cases.width(self.b):
            raise FibrinError("binding replay does not match the current function signature")
        if saved.probe is not None and (
            saved.probe >= len(self.probes)
            or saved.choices != [4, 0] + [1] * (cases.width(self.b) - 2)
        ):
            raise FibrinError("invalid binding conversion replay")
        self.check(saved.choices, saved.probe, replay=True)
        print(f"Replayed {self.b.label} successfully", flush=True)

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
            print(f"  {self.b.label} passed {count(trials, 'Python reference case')}", flush=True)
            return
        for probe in range(len(self.probes)):
            self.check([4, 0] + [1] * (cases.width(self.b) - 2), probe)
        print(
            f"  {self.b.label} passed {count(trials, 'case')} "
            f"({count(self.errors, 'exception')}), {count(len(self.probes), 'conversion check')}",
            flush=True,
        )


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
    fail_on_new_skips: bool = False,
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
    configs = {c.name: c for c in build.project.verify}
    # A committed regression opts in to that exact sequence. Only explicit
    # selection or a class table enables generation of additional sequences.
    replay_only = {
        item.name
        for item in saved
        if item.prefix == cases.STATE and item.name not in configs and item.name not in selected
    }
    checks, machines, skipped = plan(build, spec, selected, replay_only)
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
                    if not replay and (fail_on_new_skips or selected or binding.fn.name in configs):
                        raise FibrinError(
                            f"cannot verify {binding.label}: install NumPy in the target interpreter"
                        )
                    skipped.append(f"{binding.label} (needs NumPy)")
            checks = [b for b in checks if not b.uses_numpy]
        if skipped:
            print(f"Bindings skipped {len(skipped)}: {', '.join(skipped)}", flush=True)
        active = {b.fn.name for b in checks} | {m.name for m in machines}
        if not active or (set(selected) - active):
            raise FibrinError(
                "install NumPy in the target interpreter to check the selected array bindings"
            )
        references: dict[str, Worker] = {}
        for b in checks:
            if config := configs.get(b.fn.name):
                cases.check_bounds(b, config)
        for config in configs.values():
            if (
                not config.reference
                or config.name not in active
                or (replay and saved[0].prefix == cases.PREFIX)
            ):
                continue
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
        library = compile_oracle(build, checks, machines)
        oracle = process(sys.executable, "oracle", str(library))
        runs: dict[tuple[str, str, str], _Run | SequenceRun] = {}
        for index, b in enumerate(checks):
            run = _Run(spec.name, oracle, worker, numpy, index, b)
            runs[(b.fn.name, cases.PREFIX, b.fingerprint)] = run
            if reference := references.get(b.fn.name):
                config = configs[b.fn.name]
                run = _Run(spec.name, oracle, worker, numpy, index, b, config, reference)
                runs[(b.fn.name, cases.REFERENCE, cases.fingerprint(b, config))] = run
        for index, machine in enumerate(machines, start=len(checks)):
            runs[(machine.name, cases.STATE, machine.fingerprint)] = SequenceRun(
                machine, spec.name, index, oracle, worker, references.get(machine.name)
            )
        for item in saved:
            key = (item.name, item.prefix, item.fingerprint)
            if key not in runs:
                raise FibrinError(
                    f"{item.name} binding replay does not match the current function signature "
                    "or reference configuration"
                )
            check = runs[key]
            if isinstance(check, _Run) and item.numpy != check.numpy:
                check = _Run(
                    spec.name,
                    oracle,
                    worker,
                    item.numpy,
                    check.index,
                    check.b,
                    check.config,
                    check.reference,
                )
            check.replay(item)
        if replay:
            return
        try:
            for (name, _, _), check in runs.items():
                if name not in replay_only:
                    check.run(trials, seed)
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
            f"Verified {count(len(checks) + len(machines), 'binding')}, {len(skipped)} skipped, seed {seed}",
            flush=True,
        )

"""Check a live Python object against a fresh direct Blood action prefix."""

from __future__ import annotations

import json
from dataclasses import asdict

from ..errors import FibrinError
from . import cases
from .compare import _equal, compare
from .invocation import Issue, call_text, display_value, oracle_input, shrink, wheel_options
from .plan import Binding, StateMachine
from .process import Worker
from .regressions import Mismatch


class SequenceRun:
    def __init__(
        self,
        machine: StateMachine,
        module: str,
        index: int,
        oracle: Worker,
        wheel: Worker,
        reference: Worker | None,
    ):
        self.machine = machine
        self.module = module
        self.index = index
        self.oracle = oracle
        self.wheel = wheel
        self.reference = reference
        self.initial = cases.width(machine.constructor)
        self.stride = 1 + max(cases.width(b) for b in machine.methods)
        self.width = self.initial + machine.steps * self.stride
        if self.width > 146:
            raise FibrinError(
                f"{machine.name} needs {self.width} draws. Reduce steps to fit 146 draws"
            )
        self.observations = {field.name: asdict(field.value) for field in machine.fields}
        self.failures = 0
        self.traps = 0
        self.calls = 0
        self.trace: list[str] = []

    def _check_state(
        self, b: Binding, expected: dict, state: dict, got: dict, module: str | None
    ) -> str | None:
        if problem := compare(b, expected, got, module):
            return problem
        for field in self.machine.fields:
            if field.name not in state:
                continue
            actual = got.get("state", {})
            if field.name not in actual:
                return f"missing {self.machine.name}.{field.name}"
            before, after = state[field.name], actual[field.name]
            if not _equal(field.value, before, after):
                expected_value = display_value(field.value.element, before)
                actual_value = display_value(field.value.element, after)
                return f"{self.machine.name}.{field.name} expected {expected_value!r}, got {actual_value!r}"
        return None

    def discrepancy(self, choices: list[int]) -> Issue | None:
        """A declared failure commits. A trap retains the preceding snapshot."""
        machine = self.machine
        initial = cases.case(machine.constructor, choices[: self.initial], False)
        sequence: list[tuple[int, Binding, dict]] = [(-1, machine.constructor, initial)]
        for pos in range(self.initial, len(choices), self.stride):
            tag = choices[pos] % len(machine.methods)
            method = machine.methods[tag]
            data = cases.case(method, choices[pos + 1 : pos + self.stride], False)
            sequence.append((tag, method, data))

        actions: list[dict] = []
        payload = {"initial": oracle_input(machine.constructor, initial), "actions": actions}
        state: dict = {}
        self.trace = []
        trapped = False
        try:
            for tag, b, data in sequence:
                constructing = tag < 0
                if constructing:
                    self.trace.append(
                        "obj = " + call_text(b, data).replace("__init__", machine.name, 1)
                    )
                else:
                    self.calls += 1
                    self.trace.append("obj." + call_text(b, data))
                    actions.append(
                        {"tag": tag, "data": json.dumps(oracle_input(b, data), ensure_ascii=False)}
                    )

                expected = self.oracle.request(mode="call", index=self.index, input=payload)
                failed = "trap" in expected or expected["reply"][0] == "error"
                if "trap" in expected:
                    self.traps += 1
                    trapped = True
                    if not constructing:
                        actions.pop()
                    self.oracle.close()
                else:
                    self.failures += int(failed)
                    if not (constructing and failed):
                        # The state oracle appends a snapshot even on a declared failure.
                        n = len(machine.fields)
                        raw = expected["reply"][-n:]
                        expected["reply"] = expected["reply"][:-n]
                        state = {
                            f.name: json.loads(v) for f, v in zip(machine.fields, raw, strict=True)
                        }

                options = wheel_options(b)
                options.update(
                    mode="construct" if constructing else "method",
                    case=data,
                    observe=self.observations,
                    name=machine.name if constructing else b.fn.name,
                )
                got = self.wheel.request(**options)
                note = (
                    " after a trap"
                    if "trap" in expected
                    else " after a declared failure"
                    if failed
                    else ""
                )
                if issue := self._check_state(b, expected, state, got, self.module):
                    return "stateful binding", issue + note
                if self.reference:
                    if constructing:
                        options["name"] = machine.reference.split(":")[1]
                    result = self.reference.request(**options)
                    if issue := self._check_state(b, expected, state, result, None):
                        return (
                            "stateful reference",
                            "Python reference differs from Blood and wheel. " + issue + note,
                        )
                if constructing and failed:
                    break
        finally:
            # Continue observing the same live object after a trap, then discard
            # the process before the next independently constructed instance.
            if trapped:
                self.wheel.close()
        return None

    def check(self, choices: list[int], *, replay: bool = False) -> None:
        best = choices
        try:
            issue = self.discrepancy(choices)
            if not issue:
                return
            if not replay:
                issue, best = shrink(self.oracle, choices, issue, self.discrepancy)
                # A rejected reduction may have changed the displayed trace.
                self.discrepancy(best)
        except FibrinError as exc:
            issue = ("stateful binding", str(exc))
        token = cases.encode(
            cases.Replay(
                self.machine.name, self.machine.fingerprint, best, None, False, cases.STATE
            )
        )
        raise Mismatch(issue[0], "\n".join(self.trace), issue[1], token)

    def replay(self, saved: cases.Replay) -> None:
        if saved.numpy or saved.probe is not None or len(saved.choices) > self.width:
            raise FibrinError("invalid class sequence replay")
        self.check(saved.choices, replay=True)
        print(f"Replayed {self.machine.name} successfully", flush=True)

    def run(self, trials: int, seed: int) -> None:
        self.failures = self.traps = self.calls = 0
        for trial in range(trials):
            if trial < 24 and trial % 2 == 0:
                edge = trial // 2
                choices = cases.boundary(self.machine.constructor, edge)
                for step in range(self.machine.steps):
                    index = (edge + step) % len(self.machine.methods)
                    method = self.machine.methods[index]
                    tape = cases.boundary(method, (edge + step + 1) % 12)
                    choices.extend([index, *tape, *([0] * (self.stride - 1 - len(tape)))])
            else:
                choices = self.oracle.request(
                    mode="draw", seed=(seed + trial) & cases.MAX, width=self.width
                )
            self.check(choices)
        print(
            f"  {self.machine.name} passed {trials} sequences, {self.calls} method calls, "
            f"{self.failures} declared failures, {self.traps} traps"
            + (" with Python reference" if self.reference else ""),
            flush=True,
        )

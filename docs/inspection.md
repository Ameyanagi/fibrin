# Inspect and compare the Python API

Before shipping a new wheel, check what existing Python callers will see.
For example, changing the default frame rate changes the result of
`frame_to_ns(1)` even when the function still accepts the same arguments.

## See what a module exposes

From a Fibrin checkout, run the following commands with Fibrin installed.

```sh
fibrin inspect examples/clock
fibrin inspect examples/stereo
fibrin inspect examples/stereo --json > stereo-api.json
```

The first command shows the [clock function](../examples/clock/src/clock.blood),
including the integer ranges that the Python wrapper accepts.

```text
frame_to_ns(frame: int (u32), fps: int (u32)=60) -> int (u64)  raises BaseException
```

The stereo report lists both `gain` implementations. For example,
`float32[*, 2] (C-contiguous, writable, borrowed)` means any number of frames
with exactly two channels. The wrapper writes into the caller's memory.
The `gain_into` entry describes how omitting `out=` allocates an array
and how supplying it returns the same object.

The performance notes identify potential copies and allocations. A mutable
method can clone an entire receiver even when it changes only one field.
Run `fibrin inspect benchmarks` and compare `Clip.read_next` with
`Cursor.read_next` in the [benchmark source](../benchmarks/src/bench.blood).
Use the [benchmarks](performance.md#measure-dispatch-and-receiver-snapshots)
to measure the cost on your machine.

Inspection reads and checks the compiler interface without building or
importing a wheel. It never imports the configured Python references.
Use `--offline` when the project's Blood dependencies are already cached.

## Review changes before release

Save a snapshot from the last version you support. Commit that JSON file
alongside the project. After editing the bindings, compare the current
checkout with the saved file.

```sh
fibrin inspect --json > api.json
# Edit the Blood API, then run these checks.
fibrin api diff api.json
fibrin api diff api.json --json
```

For example, changing the clock default from 60 to 30 gives this report.

```text
BREAKING  frame_to_ns.fps  default changed from 60 to 30
```

You can also compare two saved files with `fibrin api diff old.json new.json`.
This mode needs only the Fibrin CLI. Supply a directory as the second argument
to compare a project elsewhere, as in `fibrin api diff stereo-api.json examples/stereo`.

| Report | How to use it |
| --- | --- |
| `BREAKING` | Check callers. Examples include a removed method or error field, a changed default, a narrower shape, a new writable requirement or loss of `out=` identity. |
| `COMPATIBLE` | Review additions such as an optional trailing argument, an extra dtype or a wider integer input. |
| `COVERAGE` | A new or previously checked export will be skipped by automatic verification. |
| `REVIEW` | Check behavior that needs human judgment, including handwritten Python re-exports and stubs, dynamic attributes, runtime constants, GIL policy or changed reference settings. |

Adding an optional parameter can break callers that already pass that
keyword through `**kwargs`. For example, if `configure(timeout="slow")`
used to accept any object, adding `timeout` as an `i64` parameter rejects
that call. The diff reports the narrower type as a breaking change.

The exit code is 1 for a breaking change or an invalid input. With
`--fail-on-new-skips`, a coverage warning also fails the command.
Some manual review notes always appear, even when you compare a file to
itself. The comparison cannot determine whether an algorithm still returns
the right answer. Keep semantic tests and [Python references](testing.md#compare-a-port-with-the-original-python-function)
for that.

## Keep verification coverage

The verification plan describes which comparisons Fibrin can run. It
doesn't count executed lines or prove that a test passed.

| Mode | What `verify --bindings` runs |
| --- | --- |
| `direct` | Calls through the wheel and directly in Blood, plus conversion checks |
| `reference` | Direct checks and additional cases against an independent Python callable |
| `stateful` | Construction, method sequences and public field checks for an opted-in class |
| `skipped` | No generated cases for this target. See the reason and cover it with explicit tests. |

```sh
fibrin api diff api.json --fail-on-new-skips
fibrin verify --fail-on-new-skips api.json
```

The first command checks compatibility and the static plan. The second
checks the plan and runs the full binding suite. Omit `--binding` and
`--replay` when using this guard. It also fails if the selected
Python interpreter lacks NumPy for a required check. A previously
acknowledged skip can stay in the baseline. A removed export is an API
change and belongs in the first check. Update the baseline after reviewing
the changes.

## Read the JSON

The schema identifier is `fibrin.api/v1`. Each entry in `functions` is a
list of signatures keyed by the qualified Python name. Constructors use
`Class.__init__` and describe the object created by calling the class.
Parameters include the Python name, calling convention, rendered default,
native type and buffer constraints where applicable. A wildcard dimension
is `null` inside a shape list. A `null` shape allows any rank.

`classes`, `exceptions` and `constants` describe the remaining exported
types and names. `verification` lists targets by name, with a dtype suffix
for overloads. `diagnostics` holds performance notes and `review` lists
cases for manual inspection. The diff JSON contains `ok` and a list of
`changes` with `level`, `target` and `message`. Invalid snapshots return
`ok: false` and an `error` message.

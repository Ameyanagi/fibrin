# Verify a Python port

This extension converts a frame number to an integer timestamp in nanoseconds.
The first frame at 60 fps starts at 16,666,666 ns when rounded down. Rounding
to the nearest integer gives 16,666,667 ns instead.

Run these commands from the Fibrin repository with the current checkout installed.

```sh
fibrin verify examples/clock --binding frame_to_ns --seed 42
fibrin verify examples/clock --replay tests/fibrin/rounding.json
```

The test compares three implementations of the call. The original Python
calculation lives in `tests/reference.py`, the Blood function in
`src/clock.blood` and the generated wrapper in the built wheel. The Python
reference and saved case are test inputs in the sdist. Neither ships in
the wheel.

To see a failure, add `+ rate / 2u64` inside the numerator in
`src/clock.blood` and run the same commands. The wrapper and Blood still
agree, while the saved case detects the change.

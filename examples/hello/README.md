# Hello Fibrin

A small native module with two functions and a mutable counter. Build this project with `fibrin build` or install it into a virtual environment with `fibrin develop`.

```python
import hello

assert hello.add(19, 23) == 42
assert hello.greet() == "Hello, world!"
counter = hello.Counter(40)
assert counter.increment(by=2) == 42
```

From this directory, run `fibrin verify --binding Counter --seed 42`
to generate sequences of increments. The verifier compares the return
value and `counter.value` with direct Blood calls, including after overflow.

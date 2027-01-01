# Vector math

Run `fibrin verify --engine both` in this directory. The first run fetches Blood's locked `verify` test dependency. The native and VM tests check vector scaling and indexing against simple reference calculations. The Python tests call the built extension with `array.array` and `memoryview`. NumPy is optional.

Run `fibrin verify --blood-only --engine vm --seeds 10:20` to run the same properties with seeds 10 through 29. Each seed drives 50 generated cases per property.

After `fibrin develop` inside a virtual environment, use the module directly.

```python
from array import array
from vector_math import dot, scale_in_place, total

a = array("d", [1, 2, 3])
scale_in_place(a, by=2)
assert dot(a, a) == 56
assert total(memoryview(a)[::-1]) == 12
```

`scale_in_place` requires exclusive access to its argument for the entire call.

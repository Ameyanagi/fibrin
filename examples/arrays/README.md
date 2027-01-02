# Vector math

Run `fibrin verify --engine both --bindings` in this directory. The first run fetches Blood's locked `verify` test dependency. The native and VM tests check vector scaling and indexing against simple reference calculations. Fibrin then compares the Python extension with direct Blood calls. The Python tests use `array.array` and `memoryview`. NumPy is optional.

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

## Use a NumPy matrix

With NumPy installed, try the [three matrix functions](src/vectors.blood).

```python
import numpy as np
from vector_math import add_at, amplify_into, read_matrix

x = np.arange(12.0).reshape(3, 4)
add_at(x, 1, -1, 10.0)
assert read_matrix(x.T[::-1], 0, 1) == 17.0
result = amplify_into(x, 2.0)
assert amplify_into(x, 3.0, out=result) is result
np.testing.assert_array_equal(result, 3 * x)
```

`add_at` receives the shape and strides through an implicit `py.Layout` argument. `read_matrix` uses a read-only `py.View` over the transposed, reversed data. `amplify_into` borrows a contiguous array. It allocates a new result when you omit `out` and reuses your buffer when you supply one.

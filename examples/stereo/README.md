# Stereo gain

Use one Python name for two Blood implementations. The first buffer's dtype
selects a kernel. The stereo version checks for exactly two channels.

```sh
fibrin verify --bindings --seed 42
fibrin develop
```

```python
import numpy as np
import stereo

samples = np.array([[0.25, -0.5]], dtype=np.float32)
stereo.gain(samples, 2.0)
np.testing.assert_array_equal(samples, [[0.5, -1.0]])

quiet = stereo.gain_into(samples, 0.25)
assert quiet.dtype == np.float32
assert stereo.gain_into(samples, 0.75, out=quiet) is quiet
```

The in-place function uses `shape="*,2"`. The output version uses `rank=2`
to handle other channel counts as well. See the functions in
[gain.blood](src/gain.blood) and their independent
[NumPy references](tests/reference.py). Both accept float32 and float64.

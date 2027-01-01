import math

import pytest


@pytest.mark.parametrize("size", [0, 1, 127, 128, 129, 256, 10001])
def test_numeric_iterables(core, size):
    data = list(range(size))
    assert core.signed_numbers(data) == data
    assert core.unsigned_numbers(tuple(data)) == data
    assert core.real_numbers(iter(data)) == data
    assert core.signed_numbers(range(size)) == data


def test_numeric_protocols_and_limits(core):
    class Item:
        def __index__(self):
            return 42

        def __float__(self):
            return -1.0

    for convert, lo, hi in [
        (core.signed_numbers, -(2**63), 2**63 - 1),
        (core.unsigned_numbers, 0, 2**64 - 1),
    ]:
        assert convert([lo, Item(), hi]) == [lo, 42, hi]
        for invalid in (lo - 1, hi + 1):
            with pytest.raises(OverflowError):
                convert([invalid])
        with pytest.raises(TypeError, match="got bool"):
            convert([True])
        with pytest.raises(TypeError):
            convert([1.5])
    x, y, z, zero = core.real_numbers([Item(), math.inf, math.nan, -0.0])
    assert x == -1.0 and y == math.inf and math.isnan(z) and math.copysign(1, zero) == -1
    with pytest.raises(OverflowError):
        core.real_numbers([10**10000])


def test_bulk_conversion_preserves_exceptions_and_iteration_order(core):
    failure = RuntimeError("conversion stopped")
    seen = []

    class Item:
        def __index__(self):
            raise failure

    class Items:
        def __len__(self):
            raise AssertionError("do not call arbitrary length hints")

        def __iter__(self):
            yield from range(128)
            yield Item()
            seen.append("overread")

    for convert in (core.signed_numbers, core.unsigned_numbers, core.real_numbers):
        with pytest.raises(RuntimeError) as exc:
            convert(Items())
        assert exc.value is failure
    assert not seen

    class Append:
        def __index__(self):
            values.append(4)
            return 2

    values = [1, Append(), 3]
    assert core.signed_numbers(values) == [1, 2, 3, 4]

    class Truncate:
        def __index__(self):
            del values[1:]
            return 7

    values = [Truncate(), 1, 2]
    assert core.signed_numbers(values) == [7]

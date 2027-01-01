import math
import struct

import pytest


@pytest.mark.parametrize("size", [0, 1, 127, 128, 129, 256, 10001])
def test_numeric_iterables(core, size):
    data = list(range(size))
    assert core.signed_numbers(data) == data
    assert core.unsigned_numbers(tuple(data)) == data
    assert core.real_numbers(iter(data)) == data
    assert core.signed_numbers(range(size)) == data


@pytest.mark.parametrize("sequence", [tuple, list])
def test_numeric_subclasses_keep_their_iterator(core, sequence):
    class Values(sequence):
        def __iter__(self):
            yield 42
            yield from range(129)

        def __len__(self):
            raise AssertionError("length must not be requested")

    assert core.signed_numbers(Values([1, 2, 3])) == [42, *range(129)]


@pytest.mark.parametrize("offset", [0, 126, 127, 128, 255])
def test_numeric_list_resize_at_chunk_boundary(core, offset):
    calls = []

    class Item:
        def __index__(self):
            calls.append(offset)
            values[offset:] = [0, 29, 31]
            assert core.signed_numbers((7, 11)) == [7, 11]
            return 23

    values = [*range(offset), Item(), 0]
    assert core.signed_numbers(values) == [*range(offset), 23, 29, 31]
    assert calls == [offset]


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


@pytest.mark.parametrize("bits", [8, 16, 32])
@pytest.mark.parametrize("signed", [True, False])
def test_narrow_integers(core, bits, signed):
    convert = getattr(core, ("signed" if signed else "unsigned") + str(bits))
    first = -(2 ** (bits - 1)) if signed else 0
    last = first + 2**bits - 1
    values = [first, 0, last] * 100
    assert convert(iter(values)) == values
    for outside in (first - 1, last + 1):
        with pytest.raises(OverflowError):
            convert([0] * 128 + [outside])
    with pytest.raises(TypeError, match="got bool"):
        convert([False])

    calls = []

    class Index:
        def __index__(self):
            calls.append(True)
            return 5

    assert convert([Index()] * 130) == [5] * 130
    assert len(calls) == 130


def test_numeric_float32_and_bool(core):
    values = [1.1, -3.3, 0, -0.0, float("inf")] * 60
    converted = core.float32(iter(values))
    assert converted == [struct.unpack("=f", struct.pack("=f", v))[0] for v in values]
    assert math.copysign(1, converted[3]) == -1
    assert math.isnan(core.float32([float("nan")])[0])
    with pytest.raises(OverflowError, match="f32"):
        core.float32([1e100])
    assert core.bools(iter([False, True] * 200)) == [False, True] * 200
    assert core.bools([True])[0] is True
    for item in (0, 1, [], None):
        with pytest.raises(TypeError, match="expected bool"):
            core.bools([item])


def test_complex_converts_once_and_preserves_exceptions(core):
    seen = []
    failure = RuntimeError("complex failed")

    class Complex:
        def __complex__(self):
            seen.append(True)
            if len(seen) > 130:
                raise failure
            return -1 - 1j

    assert core.complexes([Complex()] * 130) == [-1 - 1j] * 130
    assert len(seen) == 130
    with pytest.raises(RuntimeError) as info:
        core.complexes([2, 3.5, Complex()])
    assert info.value is failure
    assert core.complexes([1, -2.5, 3j]) == [1 + 0j, -2.5 + 0j, 3j]
    with pytest.raises(TypeError, match="complex"):
        core.complexes(["42j"])

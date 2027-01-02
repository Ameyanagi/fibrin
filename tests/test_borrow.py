import array
import inspect
import math
import sys
from concurrent.futures import ThreadPoolExecutor

import pytest


def test_borrowed_slice_lifetime_and_aliases(arrays):
    a = array.array("d", [1.0, 2.0, 3.0])
    assert str(inspect.signature(arrays.scale_in_place)) == "(a, by=2.0)"
    arrays.scale_in_place(a)
    assert a.tolist() == [2, 4, 6]
    arrays.scale_in_place(a=a, by=0.5)
    assert arrays.dot(a, a) == 14.0
    assert arrays.dot(a, memoryview(a).toreadonly()) == 14.0
    assert arrays.dot(array.array("d"), array.array("d")) == 0.0
    with pytest.raises(ValueError, match="different vector lengths"):
        arrays.dot(a, a[:1])
    a.append(10)
    raw = array.array("i", range(8))
    view = memoryview(raw)
    with pytest.raises(BufferError, match="overlapping"):
        arrays.copy_into(view[:4], view[2:])
    with pytest.raises(BufferError, match="overlapping"):
        arrays.copy_into(view[3:], view[:5])
    assert arrays.copy_into(view[4:], view[:4]) == 4
    assert raw.tolist() == [0, 1, 2, 3, 0, 1, 2, 3]
    assert arrays.copy_into(view[:0], view[:0]) == 0
    view.release()
    raw.append(0)


def test_scalars_can_run_python_before_borrow(arrays):
    data = array.array("d", [1, 2])

    class Factor:
        def __float__(self):
            # An active export would prevent this resize.
            data.append(3)
            return 2.0

    arrays.scale_in_place(data, Factor())
    assert data.tolist() == [2, 4, 6]

    class Rejected:
        def __float__(self):
            raise ArithmeticError("scalar first")

    with pytest.raises(ArithmeticError, match="scalar first"):
        arrays.scale_in_place(None, Rejected())


def test_trap_before_a_rejected_argument(arrays):
    a = array.array("q", [6, 12])
    with pytest.raises(ZeroDivisionError):
        arrays.divide(a, 0)
    a.append(30)
    with pytest.raises(BufferError, match="contiguous"):
        arrays.scale_in_place(memoryview(array.array("d", range(8)))[::2])
    with pytest.raises(TypeError, match="dtype"):
        arrays.dot(a, a)
    arrays.divide(a, 3)
    assert a.tolist() == [2, 4, 10]


def test_borrowed_defaults_and_scalar_conversions(arrays):
    assert arrays.byte_at(b"abc", 2) == ord("c")
    with pytest.raises(RuntimeError, match="outside"):
        arrays.byte_at(b"", 1)
    x = bytearray(1)
    arrays.write_at(x, 0, 255)
    with pytest.raises(IndexError, match="outside destination"):
        arrays.write_at(x, 1, 0)
    with pytest.raises(BufferError):
        arrays.write_at(b"abc", 0, 42)
    for value in (-1, 256, 10**80):
        with pytest.raises(OverflowError):
            arrays.write_at(x, 0, value)
    with pytest.raises(TypeError, match="bool"):
        arrays.write_at(x, False, 1)
    x.extend(b"also released")
    assert x[0] == 255

    class Index:
        def __index__(self):
            return -3

    data = array.array("h", [21])
    assert arrays.shift(data, Index()) == 18
    assert arrays.shift(data, -128) == -107
    assert arrays.shift(data, by=127) == 148
    assert arrays.shift(data, flag=False, by=1) == 0
    with pytest.raises(TypeError, match="bool"):
        arrays.shift(data, 0, 1)
    with pytest.raises(OverflowError):
        arrays.shift(data, -129)
    floats = array.array("f", [2.25])
    assert arrays.above(floats, 2.0)
    assert not arrays.above(floats, math.inf)
    with pytest.raises(OverflowError, match="f32"):
        arrays.above(floats, 1e100)


@pytest.mark.skipif(sys.version_info < (3, 12), reason="PEP 688")
def test_borrowed_write_requests_single_writable_export(arrays):
    data = bytearray(1)
    events = []

    class Writer:
        def __buffer__(self, flags):
            assert flags & inspect.BufferFlags.WRITABLE
            events.append("acquire")
            return memoryview(data)

        def __release_buffer__(self, view):
            events.append("release")

    arrays.write_at(Writer(), 0, 42)
    assert events == ["acquire", "release"]
    assert data == b"*"
    data.clear()


def test_rejected_borrow_layouts_and_readonly(arrays):
    np = pytest.importorskip("numpy")
    values = np.arange(8.0)
    for invalid in [
        values.reshape(2, 4),
        values[::2],
        values[::-1],
        values.astype(np.dtype("f8").newbyteorder("S")),
        np.ndarray((8,), dtype="f8", buffer=bytearray(65), offset=1),
        np.array(1.0),
    ]:
        with pytest.raises(BufferError, match="borrow requires"):
            arrays.dot(invalid, invalid)
    values.flags.writeable = False
    with pytest.raises((BufferError, ValueError)):
        arrays.scale_in_place(values)
    assert arrays.dot(values, values) == 140.0


def test_concurrent_errors_release_all_loans(arrays):
    def work(seed):
        data = array.array("d", [seed, 2.0])
        empty = array.array("d")
        for _ in range(100):
            with pytest.raises(ValueError, match="different vector lengths"):
                arrays.dot(data, empty)
            assert arrays.dot(data, data) == seed * seed + 4
        data.append(0.0)
        return len(data)

    with ThreadPoolExecutor(max_workers=4) as pool:
        assert list(pool.map(work, range(12))) == [3] * 12


def test_borrowed_complex_vector_argument_and_result(arrays):
    np = pytest.importorskip("numpy")
    seen = []

    class Factor:
        def __complex__(self):
            seen.append(True)
            return 2 - 1j

    a = np.array([1 + 2j, -3j], dtype="c16")
    assert arrays.multiply_first(a, Factor()) == 4 + 3j
    assert seen == [True]
    np.testing.assert_array_equal(a, [4 + 3j, -3j])
    with pytest.raises(TypeError, match="complex"):
        arrays.multiply_first(a, "5j")
    with pytest.raises(IndexError, match="empty vector"):
        arrays.multiply_first(a[:0], 1)
    with pytest.raises(TypeError, match="dtype"):
        arrays.multiply_first(a.astype("c8"), 1)
    with pytest.raises(BufferError, match="native byte order"):
        arrays.multiply_first(a.astype(a.dtype.newbyteorder("S")), 1)
    a.flags.writeable = False
    with pytest.raises((BufferError, ValueError)):
        arrays.multiply_first(a, 1)

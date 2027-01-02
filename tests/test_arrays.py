import array
import subprocess
import sys
import textwrap
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from hypothesis import given
from hypothesis import strategies as st


@pytest.fixture(scope="module")
def np():
    return pytest.importorskip("numpy")


def test_buffer_only_api_does_not_require_numpy(arrays):
    script = textwrap.dedent(
        """
        import array, sys
        sys.path.insert(0, sys.argv[1])
        import fibrin_arrays as m
        data = array.array("d", [1., 2., 3.])
        assert m.total(data) == 6.
        assert m.pick(data, [-1]) == 3.
        m.put(data, [-1], 10.)
        assert data[-1] == 10.
        assert 'numpy' not in sys.modules
        """
    )
    subprocess.run(
        [sys.executable, "-I", "-S", "-c", script, str(Path(arrays.__file__).parent)], check=True
    )


def test_copy_releases_view_before_callback_on_success_and_failure(arrays):
    data = array.array("d", [2.0, 3.0])
    assert arrays.snapshot(data, lambda: data.append(5)) == 5.0
    assert data[-1] == 5.0
    bad = bytearray(8)
    with pytest.raises(TypeError, match="array dtype"):
        arrays.snapshot(bad, bad.clear)
    assert not bad


@pytest.mark.parametrize(
    ("symbol", "dtype"),
    [
        ("i8", "i1"),
        ("u8", "u1"),
        ("i16", "i2"),
        ("u16", "u2"),
        ("i32", "i4"),
        ("u32", "u4"),
        ("i64", "i8"),
        ("u64", "u8"),
        ("f32", "f4"),
        ("f64", "f8"),
        ("bool", "b1"),
        ("complex", "c16"),
    ],
)
def test_shapes_dtypes_and_byte_order(arrays, np, symbol, dtype):
    echo = getattr(arrays, "echo_" + symbol)
    pick = arrays.pick if symbol == "f64" else getattr(arrays, "pick_" + symbol)
    x = np.arange(42).reshape(2, 3, 7).astype(dtype)
    if symbol == "complex":
        x += 1j * x[::-1]
    if dtype[0] in "iu":
        x[0, 0, 0] = np.iinfo(x.dtype).min
        x[-1, -1, -1] = np.iinfo(x.dtype).max
    if dtype[0] == "f":
        x[0, 0, 0:4] = [np.nan, np.inf, -np.inf, -0.0]
    for a in (
        x,
        x.T,
        x[:, ::-1, ::-2],
        x[1:1],
        np.asarray(x[0, 1, 0]),
        np.broadcast_to(x[0, 0, :], (4, 7)),
        x.astype(">" + dtype),
        x.astype("<" + dtype).T,
        x.astype(">" + dtype)[::2, ::-1],
    ):
        out = echo(a)
        np.testing.assert_array_equal(out, a)
        assert out.dtype == np.dtype(dtype)
        assert out.flags.c_contiguous
        assert not np.shares_memory(out, a)
        index = (-1,) * a.ndim
        if a.size:
            np.testing.assert_equal(pick(a, index), a[index].item())
        else:
            with pytest.raises(IndexError):
                pick(a, index)
    if dtype[0] == "f":
        assert np.signbit(echo(x)[0, 0, 3])


def test_bools_are_normalized_before_entering_blood(arrays, np):
    x = np.array([0, 3, 2, 255], dtype="u1").view(np.bool_)
    assert arrays.echo_bool(x).tobytes() == bytes([0, 1, 1, 1])
    assert arrays.pick_bool(x, [1]) is True
    assert arrays.pick_bool(x, [0]) is False


def test_unaligned_buffers_and_endian_writes(arrays, np):
    for dtype in [">f8", "<f8"]:
        storage = bytearray(8 * 15 + 1)
        x = np.ndarray((3, 5), dtype=dtype, buffer=storage, offset=1)
        x[:] = np.arange(15).reshape(3, 5)
        for a in [x, x.T, x[-1::-2, 1::2], x[0:0], np.asarray(x[0, 0])]:
            np.testing.assert_array_equal(arrays.scaled(a, 3), a * 3)
            if a.size:
                indices = [-1] * a.ndim
                arrays.put(a, indices, -3.25)
                assert arrays.pick(a, indices) == -3.25
                assert a[tuple(indices)] == -3.25
            arrays.replace(a, range(a.size))
            np.testing.assert_array_equal(a, np.arange(a.size).reshape(a.shape))


def test_swapped_complex_writes_and_repeated_destinations(arrays, np):
    swapped = np.dtype("c16").newbyteorder("S")
    base = np.zeros((3, 5), dtype=swapped)
    for view in (base, base.T[::-1], base[:, -1::-2], base.reshape(-1)[3:4].reshape(())):
        items = [complex(i + 1, -i - 0.25) for i in range(view.size)]
        arrays.replace_complex(view, items)
        np.testing.assert_array_equal(view, np.asarray(items).reshape(view.shape))
        np.testing.assert_array_equal(arrays.echo_complex(view), view)
    repeated = np.lib.stride_tricks.as_strided(
        base[0, :2], shape=(3, 2), strides=(0, base.itemsize), writeable=True
    )
    arrays.replace_complex(repeated, [complex(i, -i) for i in range(6)])
    np.testing.assert_array_equal(base[0, :2], [4 - 4j, 5 - 5j])


def test_wrong_type_count_rank_and_readonly(arrays, np):
    x = np.arange(6.0).reshape(2, 3)
    for wrong in [x.astype("f4"), x.astype("i8"), x.astype("O"), x.astype("S8"), x.view("u8")]:
        with pytest.raises(TypeError):
            arrays.total(wrong)
        with pytest.raises(TypeError):
            arrays.put(wrong, [0, 0], 0)
    with pytest.raises(TypeError):
        arrays.total([1, 2])
    for indices in [[], [0], [0, 0, 0], [-3, 1], [0, 3], [-(2**63), 1]]:
        with pytest.raises(IndexError):
            arrays.pick(x, indices)
        with pytest.raises(IndexError):
            arrays.put(x, indices, 42)
    with pytest.raises(IndexError):
        arrays.pick(x[:0], [0, 0])
    with pytest.raises(ValueError, match="value count"):
        arrays.replace(x, range(5))
    with pytest.raises(ValueError, match="shape"):
        arrays.invalid()
    with pytest.raises(ValueError, match="shape"):
        arrays.make([2, 2], [0.0])
    with pytest.raises(OverflowError, match="shape"):
        arrays.make([2**63, 4], [])
    assert arrays.make([], [5.0]).shape == ()
    assert arrays.make([2, 0, 1], []).shape == (2, 0, 1)
    x.flags.writeable = False
    assert arrays.total(x) == 15
    with pytest.raises((BufferError, ValueError)):
        arrays.put(x, [1, 2], 42)
    np.testing.assert_array_equal(x.ravel(), np.arange(6.0))


@given(
    n=st.integers(1, 12),
    m=st.integers(1, 20),
    row=st.integers(-12, 11),
    col=st.integers(-20, 19),
)
def test_owned_indexing(arrays, np, n, m, row, col):
    x = np.arange(n * m, dtype=np.int32).reshape(n, m)[:, ::-1]
    if -n <= row < n and -m <= col < m:
        before = x[row, col]
        old, new = arrays.updated(x, [row, col], -9999)
        assert old == x[row, col] == before
        expected = x.copy()
        expected[row, col] = -9999
        np.testing.assert_array_equal(new, expected)
    else:
        with pytest.raises(IndexError):
            arrays.updated(x, [row, col], -1)


def test_concurrent_array_reads(arrays, np):
    x = np.arange(1 << 15, dtype="f8")
    x.flags.writeable = False
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(arrays.total, [x] * 40))
    assert results == [x.sum()] * 40


def test_typed_stubs(arrays, np, tmp_path):
    source = Path(arrays.__file__).parent / "fibrin_arrays.pyi"
    (tmp_path / source.name).write_bytes(source.read_bytes())
    (tmp_path / "use.py").write_text(
        """\
import numpy as np
from numpy.typing import NDArray
from typing import assert_type
from fibrin_arrays import echo_i64, scaled, make, amplify_into
x = np.arange(12, dtype=np.float64)
assert_type(scaled(x, 2), NDArray[np.float64])
assert_type(amplify_into(x, 2), NDArray[np.float64])
assert_type(amplify_into(x, 2, out=memoryview(bytearray(96)).cast("d")), memoryview[float])
assert_type(echo_i64(np.arange(12, dtype=np.int64)), NDArray[np.int64])
assert_type(make((2, 3), range(6)), NDArray[np.float64])
""",
        encoding="utf-8",
    )
    check = subprocess.run(
        [sys.executable, "-m", "mypy", "--strict", source.name, "use.py"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
    )
    assert check.returncode == 0, check.stdout + check.stderr

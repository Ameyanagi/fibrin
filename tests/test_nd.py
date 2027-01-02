"""Exercise the public buffer protocol through the built wheel."""

import inspect
from array import array
from itertools import product

import pytest

from fibrin.cli import main
from fibrin.scaffold import create


def test_nd_without_numpy(arrays):
    storage = array("d", [1, 2, 3, 4, 5, 6])
    with memoryview(storage).cast("B").cast("d", (2, 3)) as matrix:
        assert arrays.amplify(matrix, 2) is None
        arrays.add_at(matrix, -2, -1, 12.0)
        assert arrays.read_matrix(matrix, 0, -1) == 18.0
        assert str(inspect.signature(arrays.add_at)) == "(x, row, col, value)"
        with pytest.raises(IndexError):
            arrays.add_at(matrix, -3, 1, 1.0)
        out = array("d", [0] * 6)
        with memoryview(out).cast("B").cast("d", (2, 3)) as target:
            assert arrays.amplify_into(matrix, 0.5, out=target) is target
    storage.append(0)
    out.append(0)
    assert out.tolist() == [1, 2, 9, 4, 5, 6, 0]


def test_output_identity_and_ownership(arrays):
    np = pytest.importorskip("numpy")
    assert str(inspect.signature(arrays.amplify_into)) == "(x, by, *, out=None)"
    for shape in ((), (0,), (0, 3), (3, 0, 4), (2, 3), (2, 3, 4, 5)):
        x = np.arange(int(np.prod(shape)), dtype="f8").reshape(shape)
        expected = x.copy()
        arrays.amplify(x, -2)
        np.testing.assert_equal(x, expected * -2)
        expected *= -2
        z = arrays.amplify_into(x, 3)
        assert z.flags.owndata and z.shape == shape and z.dtype == x.dtype
        np.testing.assert_equal(z, expected * 3)
        assert arrays.amplify_into(x, 4, out=z) is z
        np.testing.assert_equal(z, expected * 4)
        np.testing.assert_equal(x, expected)
        np.testing.assert_equal(arrays.amplify_into(x, 1, out=None), expected)


def test_bad_inputs_fail_before_allocating_output(arrays, monkeypatch):
    np = pytest.importorskip("numpy")
    storage = array("f", [1, 2])
    noncontiguous = np.arange(12.0)[::2]
    fractional_stride = np.ndarray((2, 2), dtype="f8", strides=(17, 8), buffer=bytearray(48))

    def unexpected_allocation(*args, **kwargs):
        pytest.fail("allocated a result for invalid input")

    monkeypatch.setattr(np, "zeros", unexpected_allocation)
    with pytest.raises(TypeError, match=r"amplify_into\(x\).*float64.*float32"):
        arrays.amplify_into(storage, 2)
    storage.append(3)
    with pytest.raises(BufferError, match="C-contiguous"):
        arrays.amplify_into(noncontiguous, 2, out=None)
    with pytest.raises(BufferError, match="whole-element strides"):
        arrays.materialize(fractional_stride)


def test_strided_reads_keep_logical_order_and_negative_indices(arrays):
    np = pytest.importorskip("numpy")
    data = np.arange(48.0).reshape(6, 8)
    for x in (
        data.T,
        data[::-2, ::3],
        data.T[::-1, ::-1],
        data[2:2],
        np.broadcast_to(data[:1, 0], (3, 2)),
    ):
        for axis in (0, 1):
            assert arrays.matrix_info(x, axis) == x.shape[axis] * 1000 + memoryview(x).strides[axis]
        for i, j in product(range(-x.shape[0], x.shape[0]), range(-x.shape[1], x.shape[1])):
            assert arrays.read_matrix(x, i, j) == x[i, j]
        np.testing.assert_equal(arrays.materialize(x), x)
        with pytest.raises(IndexError):
            arrays.read_matrix(x, x.shape[0], 0)


def test_reject_bad_out_and_aliases(arrays):
    np = pytest.importorskip("numpy")
    x = np.arange(12.0).reshape(3, 4)
    before = x.copy()
    for dest in (x, x.reshape(-1).view().reshape(3, 4)):
        with pytest.raises(BufferError, match="overlapping"):
            arrays.amplify_into(x, 2, out=dest)
    with pytest.raises(ValueError, match=r"amplify_into\(out\).*shape"):
        arrays.amplify_into(x, 2, out=x.ravel())
    with pytest.raises(TypeError, match=r"amplify_into\(out\).*float64.*float32"):
        arrays.amplify_into(x, 2, out=np.zeros_like(x, dtype="f4"))
    with pytest.raises(TypeError):
        arrays.amplify_into(x, 2, x)
    for bad in (np.broadcast_to(np.zeros(4), (3, 4)), np.zeros((4, 3)).T, x[:, ::-1]):
        with pytest.raises((BufferError, ValueError)):
            arrays.amplify_into(x, 2, out=bad)
    with pytest.raises(BufferError, match="overlapping"):
        arrays.materialize(x[::-1], out=x)
    storage = np.arange(32.0)
    # Its last physical element lies outside the logical length of the view.
    src = storage[::4].reshape(2, 4)
    with pytest.raises(BufferError, match="overlapping"):
        arrays.materialize(src, out=storage[24:].reshape(2, 4))
    np.testing.assert_equal(x, before)
    with pytest.raises(BufferError, match="strides"):
        arrays.amplify(x[:, ::2], 2)
    with pytest.raises(BufferError, match="ndim=2"):
        arrays.scale_in_place(x)
    with pytest.raises(TypeError, match="amplify"):
        arrays.amplify([1.0], 2)
    odd = np.ndarray((2, 2), dtype="f8", strides=(17, 8), buffer=bytearray(48))
    with pytest.raises(BufferError, match="whole-element strides"):
        arrays.read_matrix(odd, 0, 0)


def test_borrow_failures_and_partial_output_cleanup(arrays):
    buffer = array("d", [1, 2, 3])
    out = array("d", [42] * 3)
    with pytest.raises(ValueError, match="expected a matrix"):
        arrays.materialize(buffer, out=out)
    buffer.append(4)
    out.append(5)
    assert out[0] == 42


@pytest.mark.parametrize(
    ("options", "signature", "problem"),
    [
        ("nd", "a: [i64]", "require @py"),
        ("borrow", "a: py.Layout", "must follow"),
        ("borrow", "mut x: py.View<i64>", "read-only"),
        ('borrow, out="target", like="x"', "x: [f64], target: [f64]", "final mut"),
        ('borrow, out="target", like="no"', "x: [f64], mut target: [f64]", "like must name"),
    ],
)
def test_invalid_layouts(tmp_path, options, signature, problem, capsys):
    root = create(tmp_path / "invalid_matrix")
    (root / "src/lib.blood").write_text(f"/// @py({options})\npub fn bad({signature}) {{}}\n")
    assert main(["check", str(root)]) == 1
    assert problem in capsys.readouterr().err


def test_help_contracts_preserve_signatures(arrays, rich):
    import pydoc

    doc = pydoc.render_doc(arrays.amplify, renderer=pydoc.plaintext)
    for expected in ("float64", "C-contiguous", "writable", "in place", "BufferError"):
        assert expected in doc
    assert str(inspect.signature(arrays.amplify)) == "(x, by)"
    for name in ("count", "result_count", "first_result"):
        fn = getattr(rich, name)
        assert "InputError (ValueError)" in fn.__doc__ and "code" in fn.__doc__
    assert "IndexError" in rich.first_override.__doc__
    assert "Attributes include code" not in rich.first_override.__doc__
    assert "LookupIssue.Expired with id, temporary" in rich.lookup.__doc__
    assert "errno, strerror and filename" in rich.read_sample.__doc__
    assert "errno" not in rich.override_io.__doc__
    assert "secret" not in rich.details.__doc__
    assert "internal" not in rich.details.__doc__
    assert "strided" in arrays.read_matrix.__doc__
    assert "new NumPy array" in arrays.amplify_into.__doc__

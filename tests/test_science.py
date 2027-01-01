"""Exercise the packages' own public adapters, without C API dependencies."""

import pytest


@pytest.fixture(scope="module")
def np():
    return pytest.importorskip("numpy")


def test_numpy_coercion_is_explicit_and_preserves_errors(arrays, np):
    assert arrays.as_doubles([[1, 2], [3, 4]]).tolist() == [[1.0, 2.0], [3.0, 4.0]]
    error = ArithmeticError("cannot materialize")

    class Broken:
        def __array__(self, dtype=None, copy=None):
            raise error

    with pytest.raises(ArithmeticError) as caught:
        arrays.as_doubles(Broken())
    assert caught.value is error
    with pytest.raises(TypeError):
        arrays.total(Broken())
    np.testing.assert_array_equal(arrays.as_doubles(np.arange(12, dtype="i4")), np.arange(12))


def test_pandas(arrays, np):
    pd = pytest.importorskip("pandas")
    frame = pd.DataFrame({"price": [2.0, 3.0], "quantity": [4.0, 5.0]})
    assert arrays.total(frame.to_numpy(copy=False)) == 14.0
    np.testing.assert_array_equal(arrays.as_doubles(frame["price"]), [2.0, 3.0])
    np.testing.assert_array_equal(arrays.as_doubles(frame), frame.to_numpy())


def test_polars(arrays, np):
    pl = pytest.importorskip("polars")
    series = pl.Series("x", [1, 2, 3])
    np.testing.assert_array_equal(arrays.as_doubles(series), np.arange(1, 4))
    np.testing.assert_array_equal(arrays.echo_i64(series.to_numpy()), np.arange(1, 4))


def test_arrow(arrays, np):
    pa = pytest.importorskip("pyarrow")
    column = pa.array(np.arange(8, dtype="f8")).slice(2, 4)
    assert arrays.total(column.to_numpy(zero_copy_only=True)) == 14.0
    np.testing.assert_array_equal(arrays.as_doubles(column), np.arange(2, 6))


def test_scipy(arrays, np):
    scipy = pytest.importorskip("scipy")
    sparse = scipy.sparse.csr_array(np.eye(4))
    assert arrays.total(sparse.data) == 4.0
    values = arrays.call_array(np.ones(8), scipy.fft.rfft)
    np.testing.assert_array_equal(values, np.array([8, 0, 0, 0, 0], dtype="c16"))


def test_sklearn(arrays, np):
    preprocessing = pytest.importorskip("sklearn.preprocessing")
    x = np.arange(12, dtype="f8").reshape(4, 3)
    transform = preprocessing.StandardScaler().fit(x).transform
    np.testing.assert_allclose(arrays.call_array(x, transform), transform(x))


def test_xarray(arrays, np):
    xr = pytest.importorskip("xarray")
    data = xr.DataArray(np.arange(12).reshape(3, 4), dims=["row", "column"])
    np.testing.assert_array_equal(arrays.as_doubles(data.T), data.values.T)


def test_pillow(arrays, np):
    image = pytest.importorskip("PIL.Image")
    x = np.arange(24, dtype="u1").reshape(2, 4, 3)
    pixels = image.fromarray(x)
    np.testing.assert_array_equal(arrays.echo_u8(np.asarray(pixels)), x)
    np.testing.assert_array_equal(arrays.as_doubles(pixels), x)


def test_pytorch_cpu(arrays, np):
    torch = pytest.importorskip("torch")
    tensor = torch.arange(6, dtype=torch.float64).reshape(2, 3).t()
    np.testing.assert_array_equal(arrays.as_doubles(tensor), tensor.numpy())
    arrays.put(tensor.numpy(), [0, 1], 42.0)
    assert tensor[0, 1].item() == 42.0
    result = arrays.call_array(tensor.numpy(), torch.from_numpy)
    assert torch.equal(result, tensor)

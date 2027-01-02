"""Test exact format dispatch with the compiled stereo example."""

import array
import inspect
import re
import subprocess
import sys
from pathlib import Path

import pytest
from conftest import installed

from fibrin.cli import main
from fibrin.compiler import Build
from fibrin.distribution import wheel
from fibrin.project import Project
from fibrin.scaffold import create
from fibrin.toolchain import Target

STEREO = Path(__file__).parents[1] / "examples/stereo"


@pytest.fixture(scope="module")
def stereo(tmp_path_factory):
    folder = tmp_path_factory.mktemp("stereo")
    built = wheel(Project.load(STEREO), Target.detect(), folder, release=False)
    yield from installed(built, "stereo")


def test_reflection_and_full_diagnostics(stereo):
    np = pytest.importorskip("numpy")
    assert str(inspect.signature(stereo.gain)) == "(x, by)"
    assert str(inspect.signature(stereo.gain_into)) == "(x, by, *, out=None)"
    assert "float32 or float64" in stereo.gain.__doc__
    assert "shape (*, 2)" in stereo.gain.__doc__
    for dtype in ("float16", "complex64", "int32", "uint8"):
        x = np.arange(8, dtype=dtype).reshape(-1, 2)
        before = x.copy()
        with pytest.raises(TypeError) as err:
            stereo.gain(x, 0.5)
        for detail in (
            "gain(x)",
            "float32",
            "float64",
            dtype,
            "shape=(4, 2)",
            f"strides={x.strides}",
        ):
            assert detail in str(err.value)
        np.testing.assert_array_equal(x, before)


@pytest.mark.parametrize("dtype", ["f4", "f8"])
def test_layout_identity_and_no_casts(stereo, dtype):
    np = pytest.importorskip("numpy")
    x = np.arange(24, dtype=dtype).reshape(12, 2)
    expected = x.copy()
    for bad in (
        x.T,
        x[::-1],
        x.astype(x.dtype.newbyteorder("S")),
        np.ndarray(x.shape, dtype=dtype, buffer=bytearray(x.nbytes + 1), offset=1),
    ):
        with pytest.raises(BufferError):
            stereo.gain(bad, 0.5)
    with pytest.raises(BufferError):
        stereo.gain_into(x, 2, out=x)
    with pytest.raises(BufferError):
        stereo.gain_into(x[:-1], 2, out=x[1:])
    with pytest.raises(ValueError, match="shape"):
        stereo.gain(x.reshape(8, 3), 2)
    with pytest.raises(ValueError, match="shape"):
        stereo.gain_into(x.ravel(), 2)
    with pytest.raises(ValueError, match="shape"):
        stereo.gain_into(x, 2, out=x.reshape(8, 3))
    wrong = np.zeros(x.shape, dtype="f8" if dtype == "f4" else "f4")
    with pytest.raises(TypeError):
        stereo.gain_into(x, 2, out=wrong)
    assert not wrong.any()
    np.testing.assert_array_equal(x, expected)
    stereo.gain(x[:0], 2)
    x.flags.writeable = False
    with pytest.raises(BufferError):
        stereo.gain(memoryview(x), 2)
    y = stereo.gain_into(x, 2)
    assert y.dtype == x.dtype
    assert stereo.gain_into(x=x, by=0.5, out=y) is y
    np.testing.assert_array_equal(y, x / 2)


def test_generic_exporters_and_overflow(stereo):
    for code in ("d", "f"):
        data = array.array(code, [4, 2])
        x = memoryview(data).cast("B").cast(code, [1, 2])
        stereo.gain(x, 0.5)
        assert data.tolist() == [2, 1]
        if code == "f":
            with pytest.raises(OverflowError):
                stereo.gain(x, 1e100)
            assert data.tolist() == [2, 1]
        else:
            stereo.gain(x, 1e100)
            assert data[0] == 2e100
        x.release()
        data.append(0)


@pytest.mark.skipif(sys.version_info < (3, 12), reason="PEP 688")
def test_one_export_and_one_scalar_conversion_even_on_rejection(stereo):
    events = []

    class Multiplier:
        def __float__(self):
            events.append("float")
            return 2.0

    class Hook:
        def __init__(self, code):
            self.data = array.array(code, [2, 3])
            self.code = code

        def __buffer__(self, flags):
            assert flags & inspect.BufferFlags.WRITABLE
            events.append("acquire")
            return memoryview(self.data).cast("B").cast(self.code, [1, 2])

        def __release_buffer__(self, view):
            events.append("release")

    for code in ("f", "d", "i"):
        obj = Hook(code)
        events.clear()
        if code == "i":
            with pytest.raises(TypeError):
                stereo.gain(obj, Multiplier())
            assert obj.data.tolist() == [2, 3]
        else:
            stereo.gain(obj, Multiplier())
            assert obj.data.tolist() == [4, 6]
        assert events == ["float", "acquire", "release"]
        obj.data.append(0)


def test_typechecker_selects_exact_array_formats(stereo, tmp_path):
    pytest.importorskip("numpy")
    stub = Path(stereo.__file__).with_name("stereo.pyi")
    source = stub.read_text()
    assert source.count("def gain(") == 2
    assert source.count("def gain_into(") == 2
    assert "_DType_gain_into" in source
    (tmp_path / "stereo.pyi").write_text(source)
    use = tmp_path / "use.py"
    use.write_text(
        "from typing import assert_type\n"
        "import numpy as np\nfrom numpy.typing import NDArray\nimport stereo\n"
        "a: NDArray[np.float32] = np.ones((2, 2), np.float32)\n"
        "b: NDArray[np.float64] = np.ones((2, 2), np.float64)\n"
        "c: NDArray[np.int32] = np.ones((2, 2), np.int32)\n"
        "stereo.gain(a, 2.0)\n"
        "assert_type(stereo.gain_into(a, 2), NDArray[np.float32])\n"
        "assert_type(stereo.gain_into(b, 2, out=b), NDArray[np.float64])\n"
        # Strict mode also fails if either ignore stops being necessary.
        "stereo.gain(c, 2)  # type: ignore[arg-type]\n"
        "stereo.gain_into(a, 2, out=b)  # type: ignore[type-var]\n"
    )
    result = subprocess.run(
        [sys.executable, "-m", "mypy", "--strict", "stereo.pyi", "use.py"],
        cwd=tmp_path,
        text=True,
        capture_output=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_each_specialization_verified_and_replayed(monkeypatch, capfd):
    pytest.importorskip("numpy")
    cmd = ["verify", str(STEREO), "--offline"]
    archive = Build.archive

    def damaged(build):
        code = build.source / "fibrin_bindings.blood"
        text = code.read_text()
        call = ".r#gain64(mut a0, a1)"
        assert call in text
        code.write_text(text.replace(call, ".r#gain64(mut a0, a1 + 1.0)"))
        archive(build)

    with monkeypatch.context() as patch:
        patch.setattr(Build, "archive", damaged)
        assert main([*cmd, "--binding", "gain", "--trials", "4"]) == 1
        out, error = capfd.readouterr()
        assert "gain[float32] passed" in out
        assert "dtype=np.float64" in error
        assert "writable buffer x differs" in error
        token = re.search("fb1_[a-zA-Z0-9_-]+", error)[0]
        assert main([*cmd, "--replay", token]) == 1
        assert token in capfd.readouterr().err
    assert main([*cmd, "--replay", token]) == 0
    assert "Replayed gain[float64] successfully" in capfd.readouterr().out


def test_non_overloaded_shapes_and_fixed_views(tmp_path, capfd):
    pytest.importorskip("numpy")
    root = create(tmp_path / "dimensions")
    (root / "tests/test_add.py").unlink()
    (root / "src/lib.blood").write_text(
        '/// @py(borrow, shape="2,3,4")\n'
        "pub fn size(x: [f32]) -> u64 { x.len }\n"
        '/// @py(borrow, shape="0,2")\n'
        "pub fn empty(mut x: [f32]) -> u64 { x.len }\n"
        '/// @py(borrow, shape="*,2")\n'
        "pub fn first(x: py.View<f64>) -> f64 fails { py.Error } { x.get([0,0])? }\n"
    )
    assert main(["verify", str(root), "--offline", "--bindings", "--trials", "24"]) == 0
    assert "Verified 3 bindings" in capfd.readouterr().out

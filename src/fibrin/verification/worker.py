"""Isolated verifier worker. The target Python only needs the standard library."""

from __future__ import annotations

import array
import contextlib
import ctypes
import importlib
import importlib.util
import json
import math
import struct
import sys
from pathlib import Path
from typing import Any

CODES = {
    "u8": "B",
    "u16": "H",
    "u32": "I",
    "u64": "Q",
    "i8": "b",
    "i16": "h",
    "i32": "i",
    "i64": "q",
    "f32": "f",
    "f64": "d",
    "py.Complex": "D",
    "bool": "?",
}


class Oracle:
    def __init__(self, path: str):
        self.lib = ctypes.CDLL(path)
        self.lib.fboracle_last_trap_msg.restype = ctypes.c_char_p
        self.lib.fboracle_thread_enter.restype = ctypes.c_int32
        if self.lib.fboracle_thread_enter() != 0:
            raise RuntimeError("Blood reference runtime refused thread entry")
        self.output = ctypes.create_string_buffer(1 << 20)

    def __call__(self, request: dict) -> Any:
        u64 = ctypes.c_uint64
        mode = request["mode"]
        if mode == "draw":
            words = (u64 * request["width"])()
            self.lib.fb_draw(u64(request["seed"]), words, ctypes.c_size_t(len(words)))
            return list(words)
        if mode == "shrink":
            choices, decisions = request["choices"], request["decisions"]
            values = (u64 * len(choices))(*choices)
            flags = (ctypes.c_uint8 * len(decisions))(*decisions)
            output = (u64 * len(values))()
            fn = self.lib.fb_shrink
            fn.restype = u64
            n = fn(
                values,
                ctypes.c_size_t(len(values)),
                flags,
                ctypes.c_size_t(len(flags)),
                output,
                ctypes.c_size_t(len(values)),
            )
            if self.lib.fboracle_last_trap_code():
                raise RuntimeError("Blood shrink cursor failed")
            return list(output[: n - 1]) if n else None
        payload = json.dumps(request["input"], ensure_ascii=False, allow_nan=False).encode()
        fn = getattr(self.lib, f"fb_case_{request['index']}")
        fn.restype = u64
        n = fn(
            payload, ctypes.c_size_t(len(payload)), self.output, ctypes.c_size_t(len(self.output))
        )
        if self.lib.fboracle_last_trap_code():
            return {"trap": self.lib.fboracle_last_trap_msg().decode(errors="replace")}
        if not 0 < n <= len(self.output):
            raise RuntimeError("invalid case input or reference response larger than 1 MiB")
        return {"reply": json.loads(ctypes.string_at(self.output, n))}


def _bits(value: float, ty: str) -> int:
    # Packing to f32 alone can conceal a wrong Python result by rounding it
    # to the same bits as the reference. The adapter must widen exactly.
    if type(value) is not float:
        raise ValueError(f"expected a Python float for {ty}, got {value!r}")
    try:
        packed = struct.pack("<" + CODES[ty], value)
    except OverflowError as exc:
        raise ValueError(f"{value!r} is outside the range of {ty}") from exc
    if ty == "f32" and not math.isnan(value) and struct.unpack("<f", packed)[0] != value:
        raise ValueError(f"expected an exactly widened f32, got {value!r}")
    return int.from_bytes(packed, "little")


def _number(bits: Any, ty: str) -> float | complex:
    if ty == "py.Complex":
        return complex(_number(bits["real"], "f64"), _number(bits["imag"], "f64"))
    return struct.unpack("<" + CODES[ty], bits.to_bytes(int(ty[1:]) // 8, "little"))[0]


def _attribute(value: Any) -> Any:
    return {"float64": _bits(value, "f64")} if isinstance(value, float) else value


def _value(value: Any, spec: dict) -> Any:
    ty = spec["element"]
    if spec["kind"] == "array":
        return [
            list(value.shape),
            _value(value.ravel().tolist(), {"element": ty, "kind": "vector"}),
        ]
    if spec["kind"] in {"vector", "slice", "bytes"}:
        if ty == "py.Complex":
            return [_value(v, {"element": ty, "kind": "scalar"}) for v in value]
        return [_bits(v, ty) for v in value] if ty in ("f32", "f64") else list(value)
    if ty == "py.Complex" and value is not None:
        return {"real": _bits(value.real, "f64"), "imag": _bits(value.imag, "f64")}
    if ty in ("f32", "f64") and value is not None:
        return _bits(value, ty)
    return value


def _owned_array(np: Any, values: list, ty: str, shape: list, storage: int) -> Any:
    """Vary physical storage while preserving the logical input of the Blood call."""
    data = np.array(values, dtype=CODES[ty]).reshape(shape)
    if storage in (4, 10):
        data = data.astype(data.dtype.newbyteorder("S"))
    if storage in (1, 10) and data.ndim:
        data = data[..., ::-1].copy()[..., ::-1]
    if storage in (3, 9):
        data = data.T.copy().T
    if storage == 5:
        data.flags.writeable = False
    if storage == 7:
        unaligned = np.ndarray(shape, dtype=data.dtype, buffer=bytearray(data.nbytes + 1), offset=1)
        unaligned[...] = data
        data = unaligned
    return data


def _invalid(value: Any, ty: str, probe: str, exports: list, numpy: Any) -> Any:
    if probe == "bool":
        return True
    if probe == "integer":
        return 1
    if probe == "surrogate":
        return "\ud800"
    if probe == "f32-overflow":
        return 1e120
    if probe == "complex-text":
        return "1+2j"
    if probe == "wrong-array-dtype":
        return numpy.zeros(value.shape, dtype=("b" if ty == "u8" else "B"))
    if probe in ("underflow", "overflow"):
        bits = int(ty[1:]) - (ty[0] == "i")
        if probe == "underflow":
            return -(1 << bits) - 1 if ty[0] == "i" else -1
        return 1 << bits
    if probe == "readonly":
        return value.toreadonly()
    if probe == "strided":
        return value[::-1]
    code: Any = CODES[ty]
    if probe in ("wrong-shape", "wrong-rank") or probe.startswith("wrong-axis-"):
        shape = [1, 1] if value.ndim == 1 else [1]
        if probe.startswith("wrong-axis-"):
            axis = int(probe.rsplit("-", 1)[1])
            shape = [1] * value.ndim
            if value.shape[axis] == 1:
                shape[axis] = 2
        if numpy is not None:
            return numpy.zeros(shape, dtype=CODES[ty])
        return (
            memoryview(array.array(CODES[ty], [0] * math.prod(shape))).cast("B").cast(code, shape)
        )
    if probe == "unsupported-dtype":
        # No numeric slice accepts a boolean buffer, including overload groups.
        if numpy is not None:
            return numpy.zeros(value.shape, dtype="?")
        if not value.nbytes:
            return memoryview(array.array("b" if ty == "u8" else "B"))
        return memoryview(bytearray(math.prod(value.shape))).cast("?", list(value.shape))
    if probe == "unaligned":
        data = bytearray(value.nbytes + 1)
        if ty == "py.Complex":
            return numpy.ndarray(value.shape, dtype=code, buffer=data, offset=1)
        return memoryview(data)[1:].cast(code, shape=value.shape)
    if probe == "byte-swapped":
        return numpy.asarray(value).astype(numpy.dtype(CODES[ty]).newbyteorder("S"))
    if probe.startswith(("alias-", "overlap-")):
        index = int(probe.split("-")[1])
        _, raw, view = next(entry for entry in exports if entry[0] == index)
        if probe.startswith("alias-"):
            return view
        # Include the trailing guard in a second view, offset by one element.
        if ty == "py.Complex":
            return numpy.ndarray(value.shape, dtype=code, buffer=raw, offset=32)
        return memoryview(raw)[2:].cast("B").cast(code, shape=value.shape)
    if probe == "wrong-dtype":
        if not value.nbytes:
            if numpy is not None:
                return numpy.zeros(value.shape, dtype="?")
            return memoryview(array.array("b" if ty == "u8" else "B"))
        if ty == "py.Complex":
            return numpy.zeros(value.shape, dtype="f8")
        wrong = {
            "b": "B",
            "B": "b",
            "h": "H",
            "H": "h",
            "i": "I",
            "I": "i",
            "q": "Q",
            "Q": "q",
            "d": "q",
            "f": "i",
        }[CODES[ty]]
        return value.cast("B").cast(wrong, shape=list(value.shape))
    raise ValueError(f"unknown conversion check {probe}")


class Wheel:
    instance: Any = None

    def __init__(self, tree: str, name: str, arrays: str):
        sys.path.insert(0, tree)
        self.module = importlib.import_module(name)
        if not Path(self.module.__file__ or "").resolve().is_relative_to(Path(tree).resolve()):
            raise ImportError(f"{name} was loaded from outside the supplied wheel")
        self._load_numpy(arrays)

    def _load_numpy(self, arrays: str) -> None:
        self.numpy: Any = None
        if arrays and importlib.util.find_spec("numpy") is not None:
            self.numpy = importlib.import_module("numpy")

    def __call__(self, request: dict) -> Any:
        if request["mode"] == "numpy":
            return self.numpy is not None
        params = request["args"]
        case = request["case"]
        probe = request.get("probe")
        positional, keywords = [], {}
        exports = []
        owned = []
        dest = None
        output_index = request["output"]
        for i, p in enumerate(params):
            if case["omit"] and (p["default"] or p["implicit_none"]):
                continue
            ty = p["element"]
            value = case[f"a{i}"]
            if ty in ("f32", "f64", "py.Complex") and value is not None:
                value = (
                    [_number(x, ty) for x in value]
                    if isinstance(value, list)
                    else _number(value, ty)
                )
            if p["kind"] == "array":
                value = _owned_array(self.numpy, value, ty, case[f"s{i}"], case["storage"])
                owned.append((i, value))
            elif p["kind"] == "bytes":
                value = bytes(value)
            elif p["kind"] == "slice":
                if i == output_index and case["allocate"] and self.numpy is not None and not probe:
                    continue
                code = CODES[ty]
                shape = case[f"s{i}"]
                view: Any
                if ty == "py.Complex":
                    parts = [part for v in value for part in (v.real, v.imag)]
                    raw = array.array("d", [37, 0, *parts, 73, 0])
                else:
                    raw = array.array(code, [37, *value, 73])
                if ty == "py.Complex" or (self.numpy is not None and p["layout"] == "view"):
                    view = memoryview(
                        self.numpy.ndarray(
                            shape,
                            dtype=code,
                            buffer=raw,
                            offset=(1 + case.get(f"o{i}", 0)) * self.numpy.dtype(code).itemsize,
                            strides=case.get(f"t{i}"),
                        )
                    )
                elif not value and len(shape) > 1:
                    view = memoryview(self.numpy.empty(shape, dtype=code))
                else:
                    view = memoryview(raw)[1:-1]
                    if len(shape) != 1:
                        view = view.cast("B").cast(code, shape=shape)
                    if case.get(f"o{i}", 0):
                        view = view[::-1]
                exports.append((i, raw, view))
                # Exercise NumPy's own buffer exporter as well as memoryview.
                value = (
                    self.numpy.asarray(view) if self.numpy and case["numpy"] and not probe else view
                )
                if i == output_index:
                    dest = value
            if probe and i == probe[0]:
                value = _invalid(value, ty, probe[1], exports, self.numpy)
            if p["keyword"]:
                keywords[p["name"]] = value
            else:
                positional.append(value)
        response: dict[str, Any] = {}
        if request["mode"] == "construct":
            self.instance = None
        target = self.instance if request["mode"] == "method" else self.module
        function = getattr(target, request["name"])
        try:
            result = function(*positional, **keywords)
        except BaseException as exc:
            if output_index >= 0 and dest is None:
                response["discarded_output"] = True
            response["error"] = {
                "name": type(exc).__qualname__,
                "message": str(exc),
                "module": type(exc).__module__,
                "bases": [cls.__qualname__ for cls in type(exc).__mro__],
                "attrs": {
                    name: _attribute(getattr(exc, name))
                    for name in request["fields"]
                    if hasattr(exc, name)
                },
            }
        else:
            if request["mode"] == "construct":
                self.instance = result
                result = None
            elif request.get("return_self"):
                if result is not self.instance:
                    response["problem"] = f"{request['name']} did not return the same object"
                result = None
            if output_index >= 0:
                if dest is not None and dest is not result:
                    response["problem"] = "out did not return the supplied object"
                if dest is None:
                    if list(result.shape) != case[
                        f"s{output_index}"
                    ] or result.dtype != self.numpy.dtype(CODES[params[output_index]["element"]]):
                        response["problem"] = "allocated output shape or dtype changed"
                    response["allocated"] = _value(result.ravel().tolist(), params[output_index])
                result = None
            spec = request["result"]
            response["type"] = type(result).__name__
            try:
                response["value"] = _value(result, spec)
            except ValueError as exc:
                response["problem"] = str(exc)
            if spec["kind"] == "array" and result is not None:
                response["dtype"] = result.dtype.str[1:]
                if not result.flags.c_contiguous or not result.dtype.isnative:
                    response["problem"] = "py.Array result must have native, C-contiguous storage"
                if any(self.numpy.shares_memory(result, source) for _, source in owned):
                    response["problem"] = "py.Array result shares memory with an input"
        if "observe" in request and self.instance is not None:
            response["state"] = {
                name: _value(getattr(self.instance, name), spec)
                for name, spec in request["observe"].items()
            }
        for i, source in owned:
            if _value(source, params[i]) != [case[f"s{i}"], case[f"a{i}"]]:
                response["problem"] = f"owned array changed input {params[i]['name']}"
        mutations = []
        for i, raw, _view in exports:
            p = params[i]
            storage = (
                self.numpy.frombuffer(raw, dtype="D").tolist()
                if p["element"] == "py.Complex"
                else raw
            )
            if storage[0] != 37 or storage[-1] != 73:
                response["problem"] = f"guard changed for {p['name']}"
            contents = _value(storage[1:-1], p)
            if probe and contents != case[f"a{i}"]:
                response["problem"] = f"rejected input changed {p['name']}"
            if p["mode"] == "mut":
                mutations.append(contents)
            elif contents != case[f"a{i}"]:
                response["problem"] = f"read-only data changed for {p['name']}"
        if "allocated" in response:
            mutations.append(response.pop("allocated"))
        response["mutations"] = mutations
        # Release the test's own views and prove the extension released its
        # exports, including on failed conversions and exceptions.
        positional.clear()
        keywords.clear()
        value = dest = None
        for _, raw, view in exports:
            try:
                view.release()
                raw.append(0)
            except BufferError:
                response["problem"] = "borrowed buffer still exported after return"
        return response


class Reference(Wheel):
    """Construct fresh, identical inputs without importing the native wheel."""

    def __init__(self, path: str, symbol: str, arrays: str):
        self._load_numpy(arrays)
        spec = importlib.util.spec_from_file_location("_fibrin_reference", path)
        if not spec:
            raise ImportError(f"cannot load {path}")
        self.module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = self.module
        sys.path.insert(0, str(Path(path).parent))
        # Read the selected source even after rapid edits with identical file size.
        exec(compile(Path(path).read_bytes(), path, "exec"), self.module.__dict__)
        if not callable(getattr(self.module, symbol, None)):
            raise TypeError(f"{path}:{symbol} is not callable")


def main() -> None:
    target: Oracle | Wheel
    with contextlib.redirect_stdout(sys.stderr):
        if sys.argv[1] == "oracle":
            target = Oracle(sys.argv[2])
        elif sys.argv[1] == "reference":
            target = Reference(*sys.argv[2:5])
        else:
            target = Wheel(*sys.argv[2:5])
    if sys.platform.startswith("linux"):
        import resource

        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
        current = int(Path("/proc/self/statm").read_text().split()[0])
        import os

        limit = current * os.sysconf("SC_PAGE_SIZE") + 1024**3
        soft, hard = resource.getrlimit(resource.RLIMIT_AS)
        if soft == resource.RLIM_INFINITY or limit < soft:
            resource.setrlimit(resource.RLIMIT_AS, (limit, hard))
    print("ready", flush=True)
    for line in sys.stdin:
        try:
            with contextlib.redirect_stdout(sys.stderr):
                reply = target(json.loads(line))
            print(json.dumps({"data": reply}, allow_nan=False), flush=True)
        except Exception as exc:
            print(json.dumps({"error": f"{type(exc).__name__}: {exc}"}), flush=True)


if __name__ == "__main__":
    main()

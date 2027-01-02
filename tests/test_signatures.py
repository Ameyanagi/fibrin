from __future__ import annotations

import inspect

import pytest

from fibrin import cli
from fibrin.errors import FibrinError
from fibrin.model import Interface, Module
from fibrin.scaffold import create
from fibrin.signatures import (
    MISSING,
    blood_literal,
    default_value,
    directives,
    parse_signature,
    python_signature,
    split_top,
)


def test_parse_nested_signature():
    parsed = parse_signature(
        'pub fn lab.check(move x: Vec<Option<(i32, str)>>, label: str = "a,b") '
        "-> Result<Map<str, (u64, str)>, py.Error> needs { py.Python } fails { A, B }"
    )
    assert [(p.name, p.mode, p.ty) for p in parsed.params] == [
        ("x", "move", "Vec<Option<(i32, str)>>"),
        ("label", "", "str"),
    ]
    assert parsed.params[1].default == '"a,b"'
    assert parsed.result == "Result<Map<str, (u64, str)>, py.Error>"
    assert parsed.failures == ["A", "B"]
    assert parsed.needs == ["py.Python"]
    assert parse_signature("fn lab.empty()").result == "()"
    assert parse_signature("fn lab.empty() -> (str, i32)").params == []
    assert parse_signature("fn lab.escaped(r#class: str)").params[0].name == "class_"


def test_preconditions_are_contract_clauses():
    sig = r'pub fn f(s: str = "a \"requires\" )") -> str ensures { r => r != "requires" }'
    assert not parse_signature(sig).has_precondition
    assert parse_signature(sig + " requires s.len < 4").has_precondition


def test_directives_accept_flags_in_any_order():
    doc, opts = directives(
        """First line.
@py(name="combine", nogil, signature='(left, text="x,y")')
@py(asyncio=true)
Last line."""
    )
    assert doc == "First line.\nLast line."
    assert opts == {
        "name": "combine",
        "nogil": True,
        "signature": '(left, text="x,y")',
        "asyncio": True,
        "marked": True,
    }
    assert directives("@py") == ("", {"marked": True})
    assert directives("@pydoc is ordinary text")[1] == {}
    assert split_top("str, Vec<(i64, str)>, (a, b)") == ["str", "Vec<(i64, str)>", "(a, b)"]


@pytest.mark.parametrize(
    "doc",
    [
        "@py(,,)",
        "@py(nogil, nogil)",
        "@py(nogil)\n@py(nogil=false)",
        "@py(**values)",
        "@py(name=compute())",
        "@py(name=1)",
        "@py(name='broken)",
        "@py(open(",
        "@py() or call()",
    ],
)
def test_invalid_directives(doc):
    with pytest.raises(FibrinError):
        directives(doc)


def test_python_parameters():
    params = python_signature("(n, /, name='x', *rest, strict=False, **kwargs)")
    assert [p.kind.name for p in params] == [
        "POSITIONAL_ONLY",
        "POSITIONAL_OR_KEYWORD",
        "VAR_POSITIONAL",
        "KEYWORD_ONLY",
        "VAR_KEYWORD",
    ]
    assert params[0].default is MISSING
    assert params[1].default == "x"
    assert params[3].default is False
    assert str(inspect.Signature(params)) == "(n, /, name='x', *rest, strict=False, **kwargs)"


@pytest.mark.parametrize(
    "source",
    ["(x, x)", "(x: int)", "(x=func())", "(x=1, y)", "(*,)", "() -> int", "():\n    pass\nx = 5"],
)
def test_invalid_python_signature(source):
    with pytest.raises(FibrinError):
        python_signature(source)


def test_default_literals():
    assert default_value(".Some(4u8)") == 4
    assert default_value(".None") is None
    assert default_value('"$$price"') == "$price"
    assert default_value("Other.make()") is Ellipsis
    assert blood_literal("$price", "str") == '"$$price"'
    assert blood_literal(None, "Option<u8>") == ".None"
    assert blood_literal(True, "Option<bool>") == ".Some(true)"
    assert blood_literal(-128, "i8") == "-128"
    for invalid in (True, -1, 256, "3"):
        with pytest.raises(FibrinError):
            blood_literal(invalid, "u8")


def interface(*declarations, explicit=False, rich_errors=False):
    module = Module("lab", "lab", "1", "", rich_errors=rich_errors)
    return Interface(module, explicit).load(list(declarations))


def function(name, sig, doc=""):
    return {"kind": "fn", "name": "lab." + name, "sig": f"pub fn lab.{name}{sig}", "doc": doc}


def record(doc=""):
    return {
        "kind": "struct",
        "name": "lab.Sample",
        "doc": doc,
        "member_docs": [{"name": "n", "ty": "i64"}],
    }


@pytest.mark.parametrize(
    "base,member",
    [
        ("Exception", "args"),
        ("TypeError", "__traceback__"),
        ("LookupError", "add_note"),
        ("OSError", "filename"),
        ("ImportError", "name"),
        ("ValueError", "__match_args__"),
    ],
)
def test_error_fields_cannot_replace_inherited_behavior(base, member):
    declaration = record(f'@py(exception="{base}")')
    field = declaration["member_docs"][0]
    field["name"] = member
    assert not interface(declaration).exceptions[0].details
    with pytest.raises(FibrinError, match="reserved"):
        interface(declaration, rich_errors=True)
    field["doc"] = '@py(name="detail")'
    exc = interface(declaration, rich_errors=True).exceptions[0]
    assert [d.name for d in exc.details] == ["detail"]
    field["doc"] = "@py(skip)"
    assert not interface(declaration, rich_errors=True).exceptions[0].details


def test_rich_error_conflicts_and_constructor_diagnostics():
    declaration = record('@py(exception="ValueError")')
    declaration["member_docs"].append({"name": "m", "ty": "u8", "doc": '@py(name="n")'})
    with pytest.raises(FibrinError, match="duplicate exception member"):
        interface(declaration, rich_errors=True)
    for base in ("ExceptionGroup", "UnicodeDecodeError"):
        with pytest.raises(FibrinError, match="single error message"):
            interface(record(f'@py(exception="{base}")'), rich_errors=True)
        with pytest.raises(FibrinError, match="single error message"):
            interface(function("f", "() fails { E }", f'@py(error="{base}")'), rich_errors=True)


def test_opaque_errors_cannot_swallow_python_exceptions():
    with pytest.raises(FibrinError, match=r"foreign\.Failure.*propagate py.Error"):
        interface(function("f", "() fails { foreign.Failure, py.Error }"), rich_errors=True)
    with pytest.raises(FibrinError, match="std.Show"):
        interface(
            function("f", "() fails { foreign.Failure, std.Io }", "@py(show_error)"),
            rich_errors=True,
        )


def test_recognize_standard_failures_only_when_unambiguous():
    f = function("f", "() -> Result<i64, NotFound> fails { NotFound, std.Malformed }")
    module = interface(f, rich_errors=True)
    assert module.functions[0].failures == ["std.NotFound", "std.Malformed"]
    assert module.types[module.functions[0].result].failure == "std.NotFound"
    local = {**record("@py(skip)"), "name": "lab.NotFound"}
    module = interface(f, local, rich_errors=True)
    assert module.functions[0].failures == ["NotFound", "std.Malformed"]
    assert module.types[module.functions[0].result].failure == "NotFound"


@pytest.mark.parametrize(
    ("declaration", "error"),
    [
        (function("f", "()", "@py(typo)"), "unknown"),
        (function("f", "()", "@py(skip='false')"), "flag"),
        (function("f", "()", "@py(skip, typo)"), "unknown"),
        (function("f", "()", "@py(classmethod)"), "requires a method"),
        (function("f", "()", "@py(nogil, name=true)"), "string"),
        (function("f", "(x: i64)", "@py(kw_only, signature='(x)')"), "combining"),
        (function("f", "(x: i8)", "@py(signature='(x=300)')"), "outside"),
        (function("f", "()", "@py(signature='(x)')"), "counts"),
        (function("f", "(mut x: str)"), "mut"),
        (function("f", "(x: Result<i32, str>)"), "return type"),
        (function("f", "() -> py.Buffer"), "input view"),
        (function("f", "(data: py.Array<str>)"), "array element type"),
        (function("f", "(x: [str])", "@py(borrow)"), "slices of fixed-width"),
        (function("f", "(x: [bool])", "@py(borrow)"), "slices of fixed-width"),
        (function("f", "(x: i8)", "@py(borrow)"), "at least one numeric slice"),
        (function("f", "(x: [i64]) -> Vec<u64>", "@py(borrow)"), "scalar or unit"),
        (function("f", "(x: [u8]) needs { py.Python }", "@py(borrow)"), "service-free"),
        (function("f", "(x: [u8])", "@py(borrow, asyncio)"), "synchronous"),
        (function("f", "(x: [u8], data: str)", "@py(borrow)"), "scalar arguments"),
        (function("f", "() fails { E, py.Error }"), "propagate py.Error"),
        (function("f", "() fails { E, F }", "@py(show_error)"), "std.Show"),
        (function("f", "()", "@py(show_error)"), "std.Show"),
        (function("f", "() needs { py.Python }", "@py(nogil)"), "cannot require"),
        (function("f", "() needs { std.sys.Fs }"), "unsupported services"),
        (function("f", "(n: i32)", "@py(signature='(*args)')"), "args needs"),
        (function("f", "(n: i32)", "@py(signature='(**kw)')"), "kwargs needs"),
        (function("Sample.new", "() -> str"), "constructor must return"),
        (function("Sample.__init__", "(mut x: Sample)"), "Sample.new"),
        (function("Sample.m", "(x: Sample)", "@py(setter, getter)"), "conflicting"),
        (function("Sample.m", "(x: Sample)", "@py(init)"), "module-level"),
        (function("Sample.m", "(x: Sample)", "@py(classmethod)"), "py.Object"),
        (function("Sample.m", "(x: Sample)", "@py(setter)"), "setter signature"),
        (function("Sample.n", "(x: Sample) -> str"), "duplicate"),
        (function("Sample.m", "(move x: Sample)"), "cannot be moved"),
        (function("Sample.__dict__", "(x: Sample)"), "reserved"),
        (function("Unmarked.m", "()", "@py"), "must also be exported"),
    ],
)
def test_invalid_bindings(declaration, error):
    with pytest.raises(FibrinError, match=error):
        interface(record(), declaration)


def test_explicit_mode_and_frozen_types():
    mod = interface(
        record("@py(frozen)"),
        function("hidden", "()", "@py(skip)"),
        function("generic", "<T>(n: T) -> T"),
        function("shared", "()", "@py"),
        explicit=True,
    )
    assert [f.name for f in mod.functions] == ["shared", "n", "__init__"]
    with pytest.raises(FibrinError, match="frozen"):
        interface(record("@py(frozen)"), function("Sample.m", "(mut s: Sample)"))


@pytest.mark.parametrize(
    "declaration",
    [
        "priv struct Hidden { data: py.Buffer }",
        "/// @py(skip)\npub struct Hidden { data: Vec<py.Buffer> }",
        "priv enum Hidden { Empty, Entry { received: py.Buffer } }",
    ],
)
def test_cannot_store_hidden_buffer(tmp_path, capsys, declaration):
    project = create(tmp_path / "hidden_buffer")
    (project / "src/lib.blood").write_text(
        f"{declaration}\npub struct Sample {{ priv state: Result<i64, Hidden> }}\n"
    )
    assert cli.main(["check", str(project)]) == 1
    assert "py.Buffer is a temporary view" in capsys.readouterr().err


def test_receiver_parameter_collisions(core):
    assert list(inspect.signature(core.WithSelf).parameters) == ["self"]
    held = core.WithSelf(self=10)
    assert held.self == 10
    assert list(inspect.signature(held.sum).parameters) == ["self", "_self"]
    assert list(inspect.signature(core.WithSelf.sum).parameters) == ["__self", "self", "_self"]
    assert list(inspect.signature(core.WithSelf.build).parameters) == ["cls", "type"]
    assert held.sum(self=1, _self=2) == 13
    assert core.WithSelf.build(type=2, cls=4).self == 6


def test_internal_namespace_is_not_exported(core):
    assert not any(hasattr(core, name) for name in ("Helper", "helper", "N", "internal"))


def test_record_diagnostics():
    with pytest.raises(FibrinError, match="automatic public-field constructor"):
        interface(record("@py(record)"), function("Sample.new", "(n: i64) -> Sample"))
    with pytest.raises(FibrinError, match="order requires"):
        interface(record("@py(order)"))
    with pytest.raises(FibrinError, match="record comparisons"):
        interface(
            record("@py(record)"), function("Sample.__eq__", "(a: Sample, b: Sample) -> bool")
        )


def test_variant_diagnostics():
    item = {
        "kind": "enum",
        "name": "lab.Event",
        "member_docs": [{"name": "Ping"}, {"name": "Data", "ty": "(str)"}],
    }
    with pytest.raises(FibrinError, match="int_enum"):
        interface({**item, "doc": "@py(int_enum)"})
    with pytest.raises(FibrinError, match="frozen"):
        interface(item, function("Event.m", "(mut e: Event)"))
    with pytest.raises(FibrinError, match="variants"):
        interface(item, function("Event.make", "() -> Event", "@py(constructor)"))
    item["member_docs"][1]["doc"] = '@py(name="Ping")'
    with pytest.raises(FibrinError, match="duplicate variant"):
        interface(item)
    item["member_docs"][1]["doc"] = "@py(skip)"
    with pytest.raises(FibrinError, match="visible"):
        interface(item)
    item["member_docs"][1] = {"name": "Data", "ty": "(py.Buffer)"}
    with pytest.raises(FibrinError, match="only lives for one call"):
        interface(item)


@pytest.mark.parametrize(
    ("method", "error"),
    [
        ("__len__(s: Sample, n: i64) -> i64 { n }", "takes no arguments"),
        ("__bool__(s: Sample) -> i64 { s.n }", "must return bool"),
        ("__getitem__(s: Sample) -> i64 { s.n }", "one positional argument"),
        ("__pow__(s: Sample, n: i64, modulo: i64) -> i64 { n }", "optional modulus"),
        ("__eq__(n: i64) -> bool { n == 0 }", "instance receiver"),
    ],
)
def test_protocol_diagnostics(tmp_path, capsys, method, error):
    project = create(tmp_path / "invalid_demo")
    (project / "src/lib.blood").write_text(
        f"pub struct Sample {{ n: i64 }}\npub fn Sample.{method}\n"
    )
    assert cli.main(["check", str(project)]) == 1
    message = capsys.readouterr().err
    assert "Sample.__" in message and error in message
    assert "fibrin-gen-" not in message


@pytest.mark.parametrize(
    ("directive", "message"),
    [
        ("overload", "requires a borrowed"),
        ('shape="*,2"', "require @py"),
        ("borrow, rank=0", "rank must be"),
        ("borrow, rank=65", "rank must be"),
        ('borrow, shape="*,-2"', "nonnegative"),
        ('borrow, rank=2, shape="2,2"', "rank already"),
        ("borrow, overload", "at least two"),
    ],
)
def test_invalid_dispatch_options(directive, message):
    with pytest.raises(FibrinError, match=message):
        interface(function("scale", "(mut x: [f32])", f"@py({directive})"))


@pytest.mark.parametrize(
    ("signature", "options", "message"),
    [
        ("(mut x: [f32], by: f64)", "overload", "duplicate"),
        ("(mut x: [f64], by: f64)", "", "duplicate"),
        ("(mut x: [f64], by: f64 = 0.5)", "overload", "defaults"),
        ("(mut x: [f64], by: i32)", "overload", "scalar type"),
        ("(x: [f64], by: f64)", "overload", "buffer access"),
        ("(mut x: [f64], by: f64)", 'overload, shape="*,2"', "shape"),
        ("(mut x: [f64])", "overload", "signature"),
    ],
)
def test_reject_ambiguous_or_incompatible_overloads(signature, options, message):
    first = function("gain32", "(mut x: [f32], by: f32)", '@py(name="gain", borrow, nd, overload)')
    directive = '@py(name="gain", borrow, nd' + (f", {options}" if options else "") + ")"
    with pytest.raises(FibrinError, match=message):
        interface(first, function("gain64", signature, directive))

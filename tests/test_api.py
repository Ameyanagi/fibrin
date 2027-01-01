"""An explicit public API should agree across reflection, imports and stubs."""

import subprocess
import sys
import zipfile

from fibrin.distribution import wheel
from fibrin.project import Project
from fibrin.scaffold import create
from fibrin.toolchain import Target


def test_explicit_api_and_module_initialization(tmp_path):
    root = create(tmp_path / "pricing")
    with (root / "pyproject.toml").open("a") as stream:
        stream.write("\n[tool.fibrin]\nexplicit = true\n")
    (root / "src/lib.blood").write_text(
        """\
namespace pricing

pub fn helper(n: i64) -> i64 { n * 2 }

/// @py
pub const RATE: i64 = 7

/// @py(name="Quote")
pub struct Offer { priv price: i64 }

/// @py(constructor, kw_only)
pub fn Offer.create(price: i64) -> Offer { Offer { price } }

/// @py(getter="total")
pub fn Offer.amount(o: Offer) -> i64 { helper(o.price) }

pub fn Offer.details(o: Offer) -> i64 { o.price }

/// Multiply a price by the rate.
/// @py(name="charge", signature="(price, /, *, tax=0)")
pub fn apply(n: i64, extra: i64) -> i64 { n * RATE + extra }

/// @py(init)
pub fn initialize() needs { py.Python } fails { py.Error } {
    let m = py.module()?
    let rate = m.getattr("RATE")?
    let quote = m.getattr("Quote")?
    let args = py.dict()?
    args.set(py.string("price")?, rate)?
    m.setattr("sample", quote.call_kw([], args)?)?
}
"""
    )
    dest = tmp_path / "out"
    path = wheel(Project.load(root), Target.detect(), dest, release=False)
    with zipfile.ZipFile(path) as archive:
        stubs = archive.read("pricing.pyi").decode()
        archive.extractall(dest)
    assert "class Quote" in stubs and "def charge(" in stubs
    for hidden in ("Offer", "helper", "details", "initialize", "sample"):
        assert hidden not in stubs
    subprocess.run(
        [
            sys.executable,
            "-I",
            "-c",
            """\
import inspect, sys
sys.path.insert(0, sys.argv[1])
import pricing
assert not hasattr(pricing, "helper")
assert not hasattr(pricing, "initialize")
assert not hasattr(pricing.Quote, "details")
assert isinstance(pricing.sample, pricing.Quote)
assert pricing.sample.total == 14
assert pricing.charge(5, tax=2) == 37
assert pricing.charge.__doc__ == "Multiply a price by the rate."
assert str(inspect.signature(pricing.charge)) == "(price, /, *, tax=0)"
assert str(inspect.signature(pricing.Quote)) == "(*, price)"
""",
            str(dest),
        ],
        check=True,
    )

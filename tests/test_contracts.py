import copy
import json
import shutil
from pathlib import Path

import pytest

from fibrin import api_diff
from fibrin.cli import main
from fibrin.contracts import SCHEMA, inspect_project
from fibrin.errors import FibrinError
from fibrin.scaffold import create

ROOT = Path(__file__).parents[1]


def snapshot(root, capfd):
    assert main(["inspect", str(root), "--offline", "--json"]) == 0
    return json.loads(capfd.readouterr().out)


@pytest.fixture(scope="module")
def hello():
    return inspect_project(ROOT / "examples/hello", True)


@pytest.fixture(scope="module")
def stereo():
    return inspect_project(ROOT / "examples/stereo", True)


def test_inspect_resolved_api_and_default_without_execution(tmp_path, capfd):
    root = tmp_path / "clock"
    shutil.copytree(ROOT / "examples/clock", root, ignore=shutil.ignore_patterns("dist", ".fibrin"))
    marker = tmp_path / "ran"
    (root / "tests/reference.py").write_text(
        f"import pathlib\npathlib.Path({str(marker)!r}).touch()\n"
    )
    first = snapshot(root, capfd)
    assert first["schema"] == SCHEMA and first["module"] == "clockdemo"
    assert first["functions"]["frame_to_ns"][0]["parameters"][1] == {
        "name": "fps",
        "kind": "positional-or-keyword",
        "default": "60",
        "required": False,
        "type": "int",
        "native": "u32",
    }
    coverage = first["verification"]["frame_to_ns"]
    assert coverage["mode"] == "reference" and coverage["bounds"]["fps"] == [1, 240]
    assert not marker.exists()
    assert str(tmp_path) not in json.dumps(first)
    assert not list(root.rglob("*.whl"))
    assert snapshot(root, capfd) == first


def test_real_api_diff_and_two_file_mode(tmp_path, capfd):
    root = create(tmp_path / "tickets")
    config = root / "pyproject.toml"
    config.write_text(config.read_text() + "rich-errors = true\n")
    src = root / "src/lib.blood"
    src.write_text(
        '/// @py(exception="ValueError")\npub struct InputError { message: str, code: i64 }\n'
        "pub fn count(n: i64 = 2) -> i64 fails { InputError } {\n"
        '    if n < 0 { fail InputError { message: "negative", code: n } }\n    n\n}\n'
    )
    previous = snapshot(root, capfd)
    assert previous["exceptions"]["InputError"]["base"] == "ValueError"
    assert previous["exceptions"]["InputError"]["fields"]["code"]["native"] == "i64"
    baseline = tmp_path / "previous.json"
    baseline.write_text(json.dumps(previous))
    command = ["api", "diff", str(baseline), str(root), "--offline"]
    assert main(command) == 0
    assert "No Python API changes" in capfd.readouterr().out
    src.write_text(
        src.read_text().replace(" = 2", " = 3").replace(", code: i64", "").replace(", code: n", "")
    )
    assert main([*command, "--json"]) == 1
    report = json.loads(capfd.readouterr().out)
    assert not report["ok"]
    changes = {c["target"]: c["message"] for c in report["changes"] if c["level"] == "breaking"}
    assert changes == {"InputError.code": "removed field", "count.n": "default changed from 2 to 3"}
    current = tmp_path / "current.json"
    current.write_text(json.dumps(snapshot(root, capfd)))
    shutil.rmtree(root)
    assert main(["api", "diff", str(baseline), str(current)]) == 1
    out = capfd.readouterr().out
    assert "InputError.code" in out and "default changed" in out


def test_stateful_and_skips(hello):
    counter = hello["classes"]["Counter"]
    assert counter["fields"]["value"]["writable"]
    assert hello["functions"]["Counter.increment"][0]["mutates_receiver"]
    assert hello["verification"]["Counter"]["methods"] == ["increment"]
    assert hello["verification"]["Counter"]["mode"] == "stateful"
    assert hello["verification"]["add"]["mode"] == "direct"
    assert hello["diagnostics"] == []


def test_check_new_skips_separately_from_breaking_changes(tmp_path, capfd):
    root = create(tmp_path / "checks")
    baseline = tmp_path / "before.json"
    baseline.write_text(json.dumps(snapshot(root, capfd)))
    src = root / "src/lib.blood"
    src.write_text(src.read_text() + "\npub fn limited(n: i64) -> i64 requires n < 15 { n }\n")
    diff = ["api", "diff", str(baseline), str(root), "--offline"]
    assert main(diff) == 0
    out = capfd.readouterr().out
    assert "COVERAGE" in out and "limited" in out and "precondition" in out
    assert main([*diff, "--fail-on-new-skips"]) == 1
    assert main(["verify", str(root), "--offline", "--fail-on-new-skips", str(baseline)]) == 1
    assert "newly skipped bindings" in capfd.readouterr().err
    # An explicit baseline acknowledges the known skip, and the suite still runs.
    baseline.write_text(json.dumps(snapshot(root, capfd)))
    assert main(["verify", str(root), "--offline", "--fail-on-new-skips", str(baseline)]) == 0
    assert "add passed" in capfd.readouterr().out


def test_new_overload_and_optional_argument_are_compatible(stereo, hello):
    old = copy.deepcopy(stereo)
    for variants in old["functions"].values():
        variants.pop()
        variants[0]["dispatch"] = None
    report = api_diff.compare(old, stereo)
    assert report["ok"]
    assert all(c["level"] == "compatible" for c in report["changes"])
    assert len(report["changes"]) == 2
    new = copy.deepcopy(hello)
    fn = new["functions"]["add"][0]
    fn["parameters"].append(dict(fn["parameters"][0], name="amount", required=False, default="0"))
    assert api_diff.compare(hello, new)["ok"]
    fn["parameters"][-1]["required"] = True
    assert not api_diff.compare(hello, new)["ok"]


def test_optional_keyword_cannot_narrow_previously_accepted_kwargs(tmp_path, capfd):
    root = create(tmp_path / "options")
    source = root / "src/lib.blood"
    source.write_text(
        '/// @py(signature="(**kwargs)")\npub fn configure(kwargs: py.Object) -> i64 { 0 }\n'
    )
    before = snapshot(root, capfd)
    source.write_text(
        '/// @py(signature="(timeout=0, **kwargs)")\n'
        "pub fn configure(timeout: i64, kwargs: py.Object) -> i64 { timeout }\n"
    )
    after = snapshot(root, capfd)
    report = api_diff.compare(before, after)
    assert not report["ok"]
    (change,) = report["changes"]
    assert change["level"] == "breaking" and change["target"] == "configure.timeout"
    assert "**kwargs" in change["message"] and "i64" in change["message"]

    timeout, kwargs = after["functions"]["configure"][0]["parameters"]
    timeout["kind"] = "positional-only"
    assert api_diff.compare(before, after)["ok"]
    timeout["kind"] = "keyword-only"
    assert not api_diff.compare(before, after)["ok"]
    for param in (kwargs, before["functions"]["configure"][0]["parameters"][0]):
        param.update(type="int", native="Map<str, i32>")
    assert api_diff.compare(before, after)["ok"]
    timeout["native"] = "i32"
    assert api_diff.compare(before, after)["ok"]
    timeout["native"] = "i16"
    assert not api_diff.compare(before, after)["ok"]


def test_narrower_array_and_lost_identity_are_breaking(stereo):
    new = copy.deepcopy(stereo)
    funcs = new["functions"]
    funcs["gain"].pop()
    gain_into = funcs["gain_into"][0]
    gain_into["parameters"][0]["buffer"]["writable"] = True
    gain_into["parameters"][0]["buffer"]["shape"] = [None, 2]
    gain_into["returns"]["out_identity"] = False
    changes = api_diff.compare(stereo, new)["changes"]
    assert all(c["level"] == "breaking" for c in changes)
    assert len(changes) == 4
    assert any(c["target"] == "gain[float64]" for c in changes)
    assert any("out= identity" in c["message"] for c in changes)
    assert any("requires writable" in c["message"] for c in changes)
    assert any("buffer shape" in c["message"] for c in changes)
    wider = copy.deepcopy(stereo)
    wider["functions"]["gain"][1]["parameters"][0]["buffer"]["shape"] = None
    assert api_diff.compare(stereo, wider)["ok"]


def test_fields_methods_and_keyword_contracts(hello):
    new = copy.deepcopy(hello)
    del new["functions"]["Counter.increment"]
    new["classes"]["Counter"]["fields"]["value"]["writable"] = False
    new["functions"]["add"][0]["parameters"][0]["kind"] = "keyword-only"
    new["functions"]["greet"][0]["returns"] = {"type": "int", "native": "i32"}
    changes = api_diff.compare(hello, new)["changes"]
    assert {c["target"] for c in changes if c["level"] == "breaking"} == {
        "Counter.increment",
        "Counter.value",
        "add.a",
        "greet",
    }


def test_real_performance_diagnostics_and_rich_variants():
    benchmark = inspect_project(ROOT / "benchmarks", True)
    snapshots = {d["target"] for d in benchmark["diagnostics"] if d["code"] == "snapshot"}
    assert "Clip.read_next" in snapshots and "Cursor.read_next" not in snapshots
    assert "Series.__getitem__" not in snapshots
    assert any(
        d["code"] == "conversion" and d["target"] == "count" for d in benchmark["diagnostics"]
    )
    arrays = inspect_project(ROOT / "tests/fixtures/arrays", True)
    assert any(d["code"] == "array-copy" for d in arrays["diagnostics"])
    errors = inspect_project(ROOT / "tests/fixtures/errors", True)
    assert errors["exceptions"]["LookupIssue.Expired"]["base"] == "LookupIssue"
    assert set(errors["exceptions"]["LookupIssue.Expired"]["fields"]) == {"id", "temporary"}
    assert "services" in errors["verification"]["callback_result"]["reason"]
    assert "async" in errors["verification"]["async_count"]["reason"]


def test_inspect_handwritten_overrides_require_review(tmp_path, capfd):
    root = create(tmp_path / "mixed", mixed=True)
    (root / "python/mixed/_native.pyi").write_text("raise AssertionError\n")
    data = snapshot(root, capfd)
    assert any("re-export" in s for s in data["review"])
    assert any("stubs" in s for s in data["review"])
    assert main(["inspect", str(root), "--offline"]) == 0
    out = capfd.readouterr().out
    assert "Check by hand" in out and "add(" in out and "direct Blood" in out


@pytest.mark.parametrize(
    "invalid", ["{}", "[]", "{", '{"schema":"fibrin.api/v2"}', '{"a":1,"a":2}']
)
def test_snapshot_errors_are_actionable(invalid, tmp_path, capfd):
    path = tmp_path / "old.json"
    path.write_text(invalid)
    with pytest.raises(FibrinError, match="invalid API snapshot"):
        api_diff.read(path)
    assert main(["api", "diff", str(path), "--json"]) == 1
    assert "invalid API snapshot" in json.loads(capfd.readouterr().out)["error"]


def test_positional_names_and_order(hello):
    old = copy.deepcopy(hello)
    old["functions"]["add"][0]["parameters"][0]["kind"] = "positional-only"
    new = copy.deepcopy(old)
    new["functions"]["add"][0]["parameters"][0]["name"] = "left"
    assert api_diff.compare(old, new)["ok"]
    new = copy.deepcopy(hello)
    new["functions"]["add"][0]["parameters"].reverse()
    assert not api_diff.compare(hello, new)["ok"]


def test_settings_and_buffer_rules_in_diff(stereo, tmp_path):
    changed = copy.deepcopy(stereo)
    changed["verification"]["gain[float32]"]["reference"] = "tests/ref.py:gain"
    assert (
        api_diff.compare(stereo, changed)["changes"][0]["message"]
        == "reference verification settings changed"
    )
    param = changed["functions"]["gain"][0]["parameters"][0]
    assert param["buffer"]["aligned"]
    param["buffer"]["shape"] = [False, None]
    path = tmp_path / "invalid.json"
    path.write_text(json.dumps(changed))
    with pytest.raises(FibrinError, match="invalid buffer shape"):
        api_diff.read(path)
    param["buffer"]["shape"] = [None, 2]
    changed["functions"]["gain"][0]["parameters"].append(param)
    path.write_text(json.dumps(changed))
    with pytest.raises(FibrinError, match="invalid parameter"):
        api_diff.read(path)


def test_inspect_constructors_and_operators(tmp_path, capfd):
    data = snapshot(ROOT / "tests/fixtures/core", capfd)
    assert data["functions"]["Number.__iadd__"][0]["returns"]["type"] == "Self"
    assert data["functions"]["Countdown.__next__"][0]["returns"]["type"] == "int"
    assert "StopIteration" in data["functions"]["Countdown.__next__"][0]["raises"]
    path = tmp_path / "api.json"
    path.write_text(json.dumps(data))
    assert api_diff.read(path) == data
    assert main(["inspect", str(ROOT / "benchmarks"), "--offline"]) == 0
    rendered = capfd.readouterr().out
    assert "class Clip\n    fields  cursor:" in rendered
    assert "Clip(n: int (u64)) -> Clip" in rendered
    assert "class Clip(cursor:" not in rendered

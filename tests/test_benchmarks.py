import importlib.util
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location(
    "compare", Path(__file__).parents[1] / "benchmarks/compare.py"
)
compare = importlib.util.module_from_spec(spec)
spec.loader.exec_module(compare)


def sample():
    return {
        "host": "test",
        "median_ns": dict.fromkeys(
            compare.BULK | {"positional", "keyword", "borrowed_16", "strided_read"}, 100.0
        ),
        "peak_growth_mib": dict.fromkeys(compare.MEMORY_LIMITS, 1.0),
    }


def test_interleaved_medians_reject_sustained_regressions_only():
    base = [sample() for _ in range(3)]
    head = [sample() for _ in range(3)]
    head[0]["median_ns"]["positional"] = 250.0
    assert not compare.summarize(base, head)[1]
    head[1]["median_ns"]["positional"] = 220.0
    head[0]["median_ns"]["borrowed_1m"] = 165.0
    head[2]["median_ns"]["borrowed_1m"] = 160.0
    _, issues = compare.summarize(base, head)
    assert len(issues) == 2
    assert any("positional" in item for item in issues)
    assert any("borrowed_1m" in item for item in issues)


def test_memory_checks_include_new_operations_without_a_baseline():
    base, head = sample(), sample()
    del base["median_ns"]["reuse_out_1m"]
    head["peak_growth_mib"]["reuse_out_1m"] = 7.7
    for prior in ([], [base]):
        report, errors = compare.summarize(prior, [head])
        assert "reuse_out_1m" in report and len(errors) == 1
        assert "7.7 MiB" in errors[0]


def test_missing_or_nonfinite_results_cannot_pass():
    missing = sample()
    del missing["median_ns"]["strided_read"]
    with pytest.raises(ValueError, match="missing benchmark"):
        compare.summarize([sample()], [missing])
    invalid = sample()
    invalid["peak_growth_mib"]["history_1m"] = float("nan")
    with pytest.raises(ValueError, match="invalid history_1m"):
        compare.summarize([], [invalid])

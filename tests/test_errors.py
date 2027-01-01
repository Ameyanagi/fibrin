from array import array

import pytest


def test_mixed_errors(core):
    assert issubclass(core.InputError, ValueError)
    assert issubclass(core.LookupIssue, LookupError)
    assert core.InputError.__doc__ == "The input failed validation."
    assert core.LookupIssue.__module__ == "fibrin_probe"
    assert not hasattr(core.LookupIssue, "Index")
    assert not hasattr(core.InputError, "code")
    assert core.validate_and_call(42, str) == "42"
    for n, error, text in [
        (-1, core.InputError, "negative argument"),
        (0, core.LookupIssue, "Absent"),
        (1, core.LookupIssue, "missing value"),
        (2, core.LookupIssue, "Index(2)"),
        (3, core.LookupIssue, "Range(3, 5)"),
        (5, core.LookupIssue, "invalid index"),
        (6, core.LookupIssue, "Expired(6, false)"),
    ]:
        with pytest.raises(error) as info:
            core.validate_and_call(n, None)
        assert type(info.value) is error
        assert vars(info.value) == {}
        assert info.value.args == (text,)

    original = KeyError("preserve me")

    def fail(n):
        raise original

    with pytest.raises(KeyError) as info:
        core.validate_and_call(4, fail)
    assert info.value is original
    assert info.traceback[-1].name == "fail"


def test_typed_results(core):
    assert core.typed_result(7) == 7
    assert core.lookup_result(7) == 7
    with pytest.raises(core.InputError, match="negative value"):
        core.typed_result(-1)
    with pytest.raises(core.LookupIssue) as info:
        core.lookup_result(-1)
    assert info.value.args == ("Index(-1)",)
    with pytest.raises(IndexError) as info:
        core.override_lookup(-5)
    assert type(info.value) is IndexError
    assert info.value.args == ("Index(-5)",)
    with pytest.raises(ValueError, match="invalid integer"):
        core.python_result(-1)
    assert core.python_result(4) == 4
    with pytest.raises(RuntimeError, match="no result"):
        core.checked_void(False)
    assert core.checked_void(True) is None


def test_nested_results(core):
    assert core.result_list(True) == [("answer", 42), None]
    with pytest.raises(ArithmeticError, match="bad data"):
        core.result_list(False)
    assert core.result_list(True)[0][1] == 42


def test_show_error_on_a_hidden_type(core):
    assert not hasattr(core, "OutOfStock")
    assert core.reserve(4) == 1
    with pytest.raises(core.StockError, match="only 5 items left"):
        core.reserve(8)


def test_exception_arguments_and_inheritance(core):
    class Derived(core.InputError):
        pass

    assert core.classify_error(Derived("nested")) == (True, True, True, "nested")
    assert core.classify_error(ValueError("wrong")) == (False, True, True, "wrong")
    assert core.classify_error(KeyboardInterrupt()) == (False, False, False, "")
    assert core.match_native("InputError")
    assert core.match_native("ValueError")
    assert core.match_native("Exception")
    assert not core.match_native("IndexError")
    with pytest.raises(AttributeError):
        core.match_native("Missing")
    with pytest.raises(TypeError, match="exception class"):
        core.match_native("str")
    with pytest.raises(TypeError, match="exception instance"):
        core.classify_error(ValueError)
    error = core.native_error("oops")
    assert type(error) is core.InputError
    assert error.args == ("oops",)


def test_chain_preserves_cause_and_trace(core):
    original = LookupError("missing")

    def validate():
        raise original

    assert core.as_cause(lambda: 42) == 42
    with pytest.raises(core.InputError, match="callback failed") as info:
        core.as_cause(validate)
    assert info.value.__cause__ is original
    assert info.value.__notes__ == ["while calling the validator"]
    assert info.value.__suppress_context__
    assert original.__traceback__.tb_frame.f_code.co_name == "validate"


def test_fresh_exception_keeps_active_context(core):
    def validate():
        raise KeyError("invalid")

    try:
        raise OSError("outer")
    except OSError as outer:
        with pytest.raises(core.InputError) as info:
            core.as_cause(validate)
        assert info.value.__context__ is outer
        assert isinstance(info.value.__cause__, KeyError)
        assert info.value.__notes__ == ["while calling the validator"]

        error = ValueError("fresh")
        with pytest.raises(ValueError) as caught:
            core.Failure(error, []).reraise()
        assert caught.value is error
        assert error.__context__ is outer


def test_kernel_releases_all_loans_before_exception_init(arrays, monkeypatch):
    left = array("d", [1.0, 2.0])
    right = array("d", [3.0])

    class CheckLoans(ValueError):
        def __init__(self, message):
            left.append(4.0)
            right.append(5.0)
            assert arrays.dot(right, right) == 34.0
            super().__init__(message)

    monkeypatch.setattr(arrays, "ValueError", CheckLoans, raising=False)
    with pytest.raises(CheckLoans, match="different vector lengths"):
        arrays.dot(left, right)
    assert (len(left), len(right)) == (3, 2)


def test_stored_errors_keep_identity_and_collect_cycles(core):
    import gc
    import weakref

    class Custom(Exception):
        pass

    error = Custom("original")
    prior = Custom("earlier")
    record = core.Failure(error, [prior])
    assert record.error is error
    assert record.history[0] is prior
    with pytest.raises(Custom, match="original") as info:
        record.reraise()
    assert info.value is error
    new = Custom("new")
    record.error = new
    new.owner = prior.owner = record
    refs = [weakref.ref(obj) for obj in (new, prior, record)]
    del record, prior, new, error, info
    gc.collect()
    assert all(ref() is None for ref in refs)

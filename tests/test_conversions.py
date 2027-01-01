import datetime as dt
import math
import os
import pickle
import sys
import uuid
from pathlib import Path

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

UTC = dt.UTC
EPOCH = dt.datetime(1970, 1, 1, tzinfo=UTC)
MAX_US = (2**63 - 1) // 1000


def test_datetime_with_no_offset_is_naive(core):
    class Floating(dt.tzinfo):
        def utcoffset(self, value):
            return None

    when = dt.datetime(2025, 1, 2, 4, 5, tzinfo=Floating())
    assert core.civil(when) == when.replace(tzinfo=None)
    assert core.time_roundtrip(when.timetz()) == when.time()
    with pytest.raises(ValueError):
        core.instant(when)


def test_strict_container_kinds(core):
    from collections import UserDict
    from types import MappingProxyType

    data = {2: 10, 0: 20}
    for mapping in [data, UserDict(data), MappingProxyType(data)]:
        assert core.lookup(mapping) == data
    for seq in [[2, 0, 1], (0, 1), ""]:
        with pytest.raises(TypeError, match="mapping"):
            core.lookup(seq)
    with pytest.raises(TypeError, match="iterable of strings"):
        core.strings("together")
    assert core.strings(iter("abc")) == ["a", "b", "c"]


@given(a=st.integers(), b=st.integers())
def test_bigints(core, a, b):
    assert core.large_sum(a, b) == a + b


def test_large_integers_and_index_protocol(core):
    class Index:
        def __index__(self):
            return -(2**200)

    limit = sys.get_int_max_str_digits()
    bits = (1 << 24000) + (1 << 1000) + 1
    assert core.large_sum(bits, Index()) == bits - (1 << 200)
    assert core.large_sum(-bits, bits) == 0
    assert sys.get_int_max_str_digits() == limit
    for value in [True, 1.0, "1", b"12"]:
        with pytest.raises(TypeError):
            core.large_sum(0, value)


@given(uid=st.uuids())
def test_uuid(core, uid):
    assert core.uuid_pair(uid) == (uid, str(uid))


def test_paths(core):
    class BinaryPath:
        def __fspath__(self):
            return b"\xff/filename"

    for p in ["λ/δ", Path("a/b"), b"c/d", BinaryPath(), "./nested//dir/"]:
        assert core.path_raw(p) == os.fsencode(p)
        assert core.path_roundtrip(p) == Path(os.fsdecode(p))
    with pytest.raises(TypeError):
        core.path_roundtrip(4)
    with pytest.raises(TypeError):
        core.uuid_pair(str(uuid.uuid4()))


@given(value=st.complex_numbers(allow_nan=False))
def test_complex(core, value):
    assert core.complex_conjugate(value) == value.conjugate()


def test_numeric_protocols(core):
    class Z:
        def __complex__(self):
            return 1 - 4j

    assert core.complex_conjugate(Z()) == 1 + 4j
    assert core.complex_conjugate(2) == 2 + 0j
    z = core.complex_conjugate(complex(float("nan"), 0.0))
    assert math.isnan(z.real)
    assert math.copysign(1, z.imag) == -1
    with pytest.raises(TypeError):
        core.complex_conjugate("2j")


@settings(max_examples=75)
@given(
    size=st.integers(0, 2**31),
    start=st.one_of(st.none(), st.integers(-(2**63), 2**63 - 1)),
    stop=st.one_of(st.none(), st.integers(-(2**63), 2**63 - 1)),
    step=st.one_of(st.none(), st.integers(-100, 100).filter(bool)),
)
def test_slice_indices(core, size, start, stop, step):
    s = slice(start, stop, step)
    assert core.slice_info(s, size) == (s, s.indices(size))


def test_invalid_slices(core):
    with pytest.raises(TypeError):
        core.slice_info(3, 4)
    with pytest.raises(ValueError):
        core.slice_info(slice(None, None, 0), 5)
    with pytest.raises(OverflowError):
        core.slice_info(slice(2**64), 5)


@given(civil=st.datetimes().map(lambda d: d.replace(fold=0)))
def test_civil_times(core, civil):
    assert core.civil(civil) == civil
    assert core.date_roundtrip(civil.date()) == civil.date()
    assert core.time_roundtrip(civil.time()) == civil.time()


@given(
    micros=st.integers(-MAX_US, MAX_US),
    offset=st.integers(-86399, 86399),
)
def test_instants(core, micros, offset):
    delta = dt.timedelta(microseconds=micros)
    utc = EPOCH + delta
    zone = dt.timezone(dt.timedelta(seconds=offset))
    local = utc.astimezone(zone)
    instant, ns = core.instant(local)
    assert instant == utc and instant.tzinfo is UTC
    assert ns == micros * 1000
    assert core.from_timestamp_ns(ns) == utc
    assert core.duration_pair(delta) == (delta, ns)
    assert core.from_duration_ns(ns) == delta


@pytest.mark.parametrize("sign", [-1, 1])
def test_time_edges(core, sign):
    delta = dt.timedelta(microseconds=sign * MAX_US)
    outside = delta + dt.timedelta(microseconds=sign)
    assert core.instant(EPOCH + delta) == (EPOCH + delta, sign * MAX_US * 1000)
    with pytest.raises(OverflowError):
        core.instant(EPOCH + outside)
    with pytest.raises(OverflowError):
        core.duration_pair(outside)
    with pytest.raises(OverflowError):
        core.duration_pair(dt.timedelta(days=sign * 999999999))
    with pytest.raises(ValueError, match="precision"):
        core.from_duration_ns(sign)
    with pytest.raises(ValueError, match="precision"):
        core.from_timestamp_ns(sign)


def test_prevent_lossy_time_conversions(core):
    assert core.instant(EPOCH - dt.timedelta(microseconds=1))[1] == -1000
    with pytest.raises(TypeError):
        core.date_roundtrip(EPOCH)
    with pytest.raises(TypeError):
        core.civil("2024-02-29")
    with pytest.raises(ValueError, match="naive"):
        core.civil(EPOCH)
    with pytest.raises(ValueError, match="aware"):
        core.instant(EPOCH.replace(tzinfo=None))
    with pytest.raises(ValueError, match="naive"):
        core.time_roundtrip(EPOCH.timetz())
    with pytest.raises(ValueError, match="fold"):
        core.time_roundtrip(dt.time(0, fold=1))
    with pytest.raises(ValueError, match="fold"):
        core.civil(dt.datetime(2023, 10, 29, 2, fold=1))


def test_typed_record(core):
    uid = uuid.uuid4()
    appointment = core.Appointment(uid, EPOCH, dt.timedelta(seconds=45), "notes.txt")
    assert appointment.path == Path("notes.txt")
    assert appointment.id == uid and appointment.start is not EPOCH
    assert appointment.start == EPOCH
    assert appointment.length.total_seconds() == 45
    assert pickle.loads(pickle.dumps(appointment)) == appointment

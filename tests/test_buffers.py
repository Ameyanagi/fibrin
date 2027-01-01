import inspect
import sys

import pytest


def test_release_invalidates_aliases_and_allows_resize(core):
    raw = bytearray(b"hello")
    assert core.release_and_resize(raw, lambda: raw.extend(b"!")) is None
    assert raw == b"hello!"
    with pytest.raises(ReferenceError, match="released Fibrin buffer"):
        core.use_released(raw)
    raw.clear()


def test_reversed_byte_stride_and_single_byte_updates(core):
    raw = bytearray(b"hello")
    reverse = memoryview(raw)[::-1]
    assert core.probe_buffer(reverse) == ("B", 5, False, [5], [-1])
    assert core.layout(reverse) == (False, False, b"olleh")
    assert core.layout(b"") == (True, True, b"")
    core.first_byte(raw, ord("H"))
    assert raw == b"Hello"
    with pytest.raises(BufferError):
        core.first_byte(bytes(raw), 0)


@pytest.mark.skipif(sys.version_info < (3, 12), reason="PEP 688")
def test_write_requests_permission_and_releases_each_view_once(core):
    writable = inspect.BufferFlags.WRITABLE

    class Exporter:
        def __init__(self):
            self.data = bytearray(b"abc")
            self.requests = []
            self.releases = []

        def __buffer__(self, flags):
            write = bool(flags & writable)
            self.requests.append(write)
            view = memoryview(self.data)
            return view if write else view.toreadonly()

        def __release_buffer__(self, view):
            self.releases.append(not view.readonly)

    obj = Exporter()
    assert core.binary(obj) == b"abc"
    assert obj.requests == obj.releases == [False]
    core.patch(obj, 1, ord("X"))
    assert obj.data == b"aXc"
    assert obj.requests == obj.releases == [False, False, True]
    core.first_byte(obj, ord("B"))
    assert obj.requests == obj.releases == [False, False, True, True]
    assert obj.data == b"BXc"
    obj.data.clear()


@pytest.mark.skipif(sys.version_info < (3, 12), reason="PEP 688")
def test_reject_layout_change_before_mutation(core):
    raw = bytearray(b"123")

    class Changed:
        def __buffer__(self, flags):
            view = memoryview(raw)
            if flags & inspect.BufferFlags.WRITABLE:
                return view[1:]
            return view.toreadonly()

    with pytest.raises(BufferError, match="layout changed"):
        core.patch(Changed(), 0, ord("X"))
    assert raw == b"123"
    raw.clear()

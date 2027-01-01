import gc
import inspect
import weakref

import pytest


def test_variant_api(core):
    Message = core.Message
    assert Message.__doc__ == "A request or event."
    assert Message.Move.__doc__ == "A location in the plane."
    assert Message.Move.__module__ == core.__name__
    assert Message.Move.__qualname__ == "Message.Move"
    assert str(inspect.signature(Message.Move)) == "(x, y)"
    assert issubclass(Message.Move, Message)
    with pytest.raises(TypeError):
        Message()
    p = Message.Move(3, y=-5)
    assert isinstance(p, Message)
    assert type(p) is Message.Move
    assert p.x == 3 and p.y == -5
    assert p.__match_args__ == ("x", "y")
    assert Message.Ping.__match_args__ == ()
    match core.message_roundtrip(p):
        case Message.Move(3, y):
            assert y == -5
        case _:
            pytest.fail("failed to match a named variant")
    match core.message_roundtrip(Message.Text("hello")):
        case Message.Text(value="hello"):
            pass
        case _:
            pytest.fail("failed to match a positional variant")
    assert type(core.make_ping()) is Message.Ping
    assert core.make_move(7, 9).x == 7
    with pytest.raises(AttributeError):
        p.x = 2
    with pytest.raises(TypeError):
        Message.Move(3.5, 4)
    with pytest.raises(TypeError):
        Message.Pair("text")
    with pytest.raises(TypeError):
        core.message_roundtrip(core.Primitive.No())
    assert core.triple(core.Primitive.Count(14)).value == 42
    assert type(core.triple(core.Primitive.Yes())) is core.Primitive.Yes


def test_variant_shapes(core):
    Message = core.Message
    assert not hasattr(Message, "Blob")
    items = [
        Message.Ping(),
        None,
        Message.Text("λ"),
        Message.Move(1, 2),
        Message.Pair("python", 42),
        Message.Payload(b"\x00data"),
    ]
    out = core.message_batch(items)
    assert [type(o) for o in out] == [type(o) for o in items]
    assert out[2].value == "λ"
    assert out[4].item0 == "python"
    assert out[4].item1 == 42
    assert out[5].value == b"\x00data"
    member = next(iter(core.Color))
    assert core.message_roundtrip(Message.Marker("a", member)).color is member


def test_variant_base_methods_and_real_identity(core):
    Message = core.Message
    assert Message.owner() is Message
    assert Message.Ping.owner() is Message.Ping
    assert Message.new("hello") == Message.Text("hello")
    assert Message.Ping().is_ping
    assert not Message.Move(1, 2).is_ping
    assert Message.Move(1, 2).shifted() == Message.Move(2, 3)
    assert Message.Move(1, 2).shifted(offset=-2) == Message.Move(-1, 0)
    assert Message.Text("hi").shifted().value == "hi"

    class Pretender:
        @property
        def __class__(self):
            raise AssertionError("must not access __class__")

    with pytest.raises(TypeError, match="variant of"):
        core.message_roundtrip(Pretender())


def test_collect_variant_graph(core):
    Message = core.Message

    class Holder:
        pass

    holder = Holder()
    error = RuntimeError("stored")
    holder.envelope = core.Envelope(
        Message.Tag(holder), [Message.Failure(error), Message.Many([holder, error])]
    )
    message = holder.envelope.message
    assert message.value is holder
    history = holder.envelope.history
    assert history[0].error is error
    assert history[1].item0 == [holder, error]
    assert history[1].item1 is None
    refs = [weakref.ref(item) for item in (message, holder.envelope, holder, *history)]
    del holder, message, history, error
    gc.collect()
    assert all(ref() is None for ref in refs)


def test_variant_values(core):
    import copy
    import pickle

    Message = core.Message
    p = Message.Move(5, -2)
    assert repr(p) == "Message.Move(x=5, y=-2)"
    assert p == core.make_move(5, -2)
    assert p != Message.Move(-2, 5)
    assert p != Message.Pair("5", -2)
    assert p != object()
    assert p.__eq__((5, -2)) is NotImplemented
    assert len({p, Message.Move(5, -2), Message.Move(4, -2)}) == 2
    assert repr(Message.Ping()) == "Message.Ping()"
    assert Message.Ping() == core.make_ping()
    assert Message.Text("a") != Message.Text("b")
    with pytest.raises(TypeError):
        hash(Message.Tag([]))
    for v in (p, Message.Ping(), Message.Pair("hi", 3), Message.Payload(b"\x00")):
        for protocol in range(2, pickle.HIGHEST_PROTOCOL + 1):
            assert pickle.loads(pickle.dumps(v, protocol=protocol)) == v
        assert copy.copy(v) == v
        assert copy.deepcopy(v) == v
    assert p.__replace__(x=8) == Message.Move(8, -2)
    if hasattr(copy, "replace"):
        assert copy.replace(p, y=3) == Message.Move(5, 3)
    with pytest.raises(TypeError):
        p.__replace__(unknown=7)
    with pytest.raises(TypeError):
        p.__replace__(x="not a number")


def test_frozen_ordered_records(core):
    import pickle

    cls = core.Ticket
    assert str(inspect.signature(cls)) == "(*, serial, zone, memo=None)"
    assert cls.__match_args__ == ()
    with pytest.raises(TypeError):
        cls(2, "e")
    first = cls(serial=1, zone="e")
    later = first.__replace__(serial=2)
    other = first.__replace__(zone="w")
    assert first.serial == 1
    assert repr(first) == "Ticket(serial=1, zone='e', memo=None)"
    assert first == cls(zone="e", serial=1, memo=None)
    assert first != later and first != other
    assert first < other <= later
    assert later > other >= first
    assert sorted([later, first, other]) == [first, other, later]
    assert hash(first) == hash(cls(zone="e", serial=1))
    assert pickle.loads(pickle.dumps(first)) == first
    with pytest.raises(TypeError):
        _ = first < (1, "e", None)


def test_mutable_record_state(core):
    import pickle

    p = core.Product("Tea", 1.5)
    p.origin = "Kagoshima"
    p.price = 3.0
    assert repr(p) == "Product(name='Tea', price=3.0)"
    assert p == core.Product(name="Tea", price=3)
    with pytest.raises(TypeError):
        hash(p)
    restored = pickle.loads(pickle.dumps(p))
    assert restored.origin == "Kagoshima"
    assert restored == p
    assert restored is not p


def test_recursive_repr_and_callback_errors(core):
    class Trouble:
        def __repr__(self):
            raise LookupError("no repr")

        def __eq__(self, other):
            raise ValueError("no equality")

    items = []
    items.append(core.Message.Tag(items))
    assert repr(items[0]) == "Message.Tag(value=[...])"
    item = core.Message.Tag(Trouble())
    with pytest.raises(LookupError, match="no repr"):
        repr(item)
    with pytest.raises(ValueError, match="no equality"):
        _ = item == core.Message.Tag(Trouble())
    with pytest.raises(LookupError, match="no repr"):
        repr(item)


def test_fieldless_enum_renames(core):
    assert core.Category.Fresh.name == "Fresh"
    assert core.category_again(core.Category.Archived) is core.Category.Archived
    assert not hasattr(core.Category, "Old")

"""Public smoke tests for the toy Ed448 signature desk."""

from __future__ import annotations

import pytest

from ed448toy import (
    BASE,
    D,
    DOMAIN,
    H,
    MAX_CONTEXT,
    ORDER,
    P,
    SIG_LEN,
    STAGES,
    add,
    decode_point,
    encode_point,
    mul,
    new_state,
    open_signature,
    parameters,
    public_key,
    sign,
)

SEED = b"seed-one"
MESSAGE = b"hello"
CONTEXT = b"ctx"
PUBLIC = b"\x02\x87"
SIGNATURE = b"\x81\x05\x7b"


def verify(public_blob, message, signature_blob, context=b"", state=None):
    return open_signature(state or new_state(), public_blob, message, signature_blob, context)


def test_curve_and_compression() -> None:
    assert parameters()["p"] == P == 1009
    assert parameters()["d"] == D == 17
    assert parameters()["order"] == ORDER == 250
    assert parameters()["cofactor"] == H == 4
    assert parameters()["base"] == BASE
    assert add((0, 1), BASE) == BASE
    assert mul(ORDER, BASE) == (0, 1) == mul(2 * ORDER, BASE)
    assert mul(0, BASE) == (0, 1) and mul(1, BASE) == BASE
    assert mul(2, BASE) == add(BASE, BASE)
    assert mul(3, BASE) == add(add(BASE, BASE), BASE)

    assert encode_point(BASE).hex() == "02a5"
    assert encode_point(mul(2, BASE)) == b"\x00\x8f"
    assert encode_point(mul(3, BASE)) == b"\x00\x1a"
    assert encode_point(public_key(SEED)) == PUBLIC
    assert decode_point(PUBLIC) == public_key(SEED)
    assert decode_point(b"\x83\x36") == public_key(b"seed-three")
    assert decode_point(encode_point(mul(7, BASE))) == mul(7, BASE)
    with pytest.raises(ValueError):
        decode_point(b"\x03\xf1")
    with pytest.raises(ValueError):
        decode_point(b"\x80\x01")
    with pytest.raises(ValueError):
        decode_point(b"\x00")


def test_signature_vectors() -> None:
    assert SIG_LEN == 3 and MAX_CONTEXT == 16
    assert parameters()["domain"] == DOMAIN
    assert sign(SEED, MESSAGE, CONTEXT) == SIGNATURE
    assert sign(b"seed-two", b"payload") == b"\x02\x53\x2c"
    assert sign(b"seed-three", b"x", b"1234") == b"\x01\x8f\x87"

    accepted = verify(PUBLIC, MESSAGE, SIGNATURE, CONTEXT)
    assert accepted["state"] == "accepted" and accepted["stage"] == "verdict"
    assert accepted["stages"] == STAGES and len(accepted["digest"]) == 32
    assert verify(PUBLIC, MESSAGE, SIGNATURE, b"other")["reason"] == "bad_signature"
    assert verify(PUBLIC, b"hell0", SIGNATURE, CONTEXT)["reason"] == "bad_signature"
    assert verify(encode_point(public_key(b"seed-two")), MESSAGE, SIGNATURE, CONTEXT)[
        "reason"
    ] == "bad_signature"


def test_scalar_window_and_context_window() -> None:
    for message in (b"a", b"bb", b"", b"long message"):
        signature = sign(SEED, message, CONTEXT)
        assert len(signature) == SIG_LEN and signature[2] < ORDER
    too_big = SIGNATURE[:2] + bytes([ORDER])
    refused = verify(PUBLIC, MESSAGE, too_big, CONTEXT)
    assert (refused["stage"], refused["reason"]) == ("scalar", "bad_scalar")
    assert refused["stages"] == STAGES[:4]
    assert verify(PUBLIC, MESSAGE, SIGNATURE[:2] + b"\x31", CONTEXT)["reason"] == "bad_signature"

    with pytest.raises(ValueError):
        sign(SEED, MESSAGE, b"x" * (MAX_CONTEXT + 1))
    long_context = b"y" * (MAX_CONTEXT + 1)
    refused = verify(PUBLIC, MESSAGE, SIGNATURE, long_context)
    assert (refused["stage"], refused["reason"]) == ("context", "bad_context")
    assert verify(PUBLIC, MESSAGE, SIGNATURE, b"")["reason"] == "bad_signature"


def test_small_order_key() -> None:
    for blob in (b"\x80\x00", b"\x03\xf0", b"\x00\x01"):
        point = decode_point(blob)
        assert mul(H, point) == (0, 1)
        refused = verify(blob, MESSAGE, SIGNATURE, CONTEXT)
        assert (refused["stage"], refused["reason"]) == ("key", "small_order_key")
        assert refused["stages"] == STAGES[:3]
    assert mul(H, public_key(SEED)) != (0, 1)
    assert verify(PUBLIC, MESSAGE, SIGNATURE, CONTEXT)["state"] == "accepted"


def test_replay_and_rollback() -> None:
    state = new_state()
    accepted = open_signature(state, PUBLIC, MESSAGE, SIGNATURE, CONTEXT)
    assert accepted["state"] == "accepted" and state["count"] == 1
    replay = open_signature(state, PUBLIC, MESSAGE, SIGNATURE, CONTEXT)
    assert (replay["stage"], replay["reason"]) == ("verdict", "replay_signature")
    assert state["count"] == 1 and len(state["used"]) == 1

    forged = SIGNATURE[:2] + bytes([SIGNATURE[2] ^ 0x01])
    fresh = new_state()
    refused = open_signature(fresh, PUBLIC, MESSAGE, forged, CONTEXT)
    assert refused["reason"] == "bad_signature"
    assert fresh == {"used": [], "count": 0}
    assert open_signature(state, PUBLIC, MESSAGE, SIGNATURE, b"other")["reason"] == "bad_signature"
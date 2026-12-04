"""Conformance tests for the task-letter curve instantiation in
``ed448toy.spec257``: -x^2 + y^2 = 1 + 3 x^2 y^2 mod 257, group order 256,
cofactor 4, base order 64.

The pinned vectors were produced by the module's own deterministic issuer
and independently checked against a from-scratch oracle in the review
scratch directory.  Tamper cases here are chosen so the tiny order-64 base
subgroup cannot collide with the pinned vector.
"""

from __future__ import annotations

import hashlib

import pytest

from ed448toy import spec257 as spec

SEED = b"seed-one"
MESSAGE = b"hello"
CONTEXT = b"ctx"
PUBLIC = b"\x00\xcd"          # encode_point(spec.public_key(SEED))
SIGNATURE = b"\x00\x0a\xf5"  # sign(SEED, MESSAGE, CONTEXT); R == BASE


def verify(pub, msg, sig, ctx=b"", state=None):
    return spec.open_signature(state or spec.new_state(), pub, msg, sig, ctx)


def test_spec257_parameters_and_curve() -> None:
    assert spec.P == 257 and spec.D == 3
    assert spec.ORDER == 256 and spec.H == 4 and spec.BASE_ORDER == 64
    assert spec.BASE == (130, 10)
    assert spec.parameters()["p"] == 257
    assert spec.encode_point(spec.BASE).hex() == "000a"
    assert spec.encode_point(spec.mul(2, spec.BASE)) == b"\x00\xd7"
    assert spec.encode_point(spec.mul(3, spec.BASE)) == b"\x80\x3d"

    assert spec.mul(64, spec.BASE) == (0, 1)
    assert spec.mul(32, spec.BASE) != (0, 1)  # exact base order 64
    assert spec.mul(256, spec.BASE) == (0, 1)
    assert spec.add((0, 1), spec.BASE) == spec.BASE


def test_spec257_pinned_vectors() -> None:
    assert spec.encode_point(spec.public_key(b"seed-one")) == PUBLIC
    assert spec.decode_point(PUBLIC) == spec.public_key(SEED)
    assert spec.decode_point(b"\x80\x0a") == spec.public_key(b"seed-two")
    assert spec.decode_point(b"\x00\xf7") == spec.public_key(b"seed-three")

    assert spec.sign(SEED, MESSAGE, CONTEXT) == SIGNATURE
    assert spec.sign(b"seed-two", b"payload") == b"\x80\x26\xd6"
    assert spec.sign(b"seed-three", b"x", b"1234") == b"\x80\x18\x85"

    accepted = verify(PUBLIC, MESSAGE, SIGNATURE, CONTEXT)
    assert accepted["state"] == "accepted"
    assert accepted["stage"] == "verdict"
    assert accepted["stages"] == spec.STAGES
    assert len(accepted["digest"]) == 32
    assert accepted["challenge"] == 172


def test_spec257_challenge_layout_independently_recomputed() -> None:
    # Re-derive c exactly from the wire fields, without using the module's
    # _challenge helper: domain || len(ctx) || ctx || R || P || message,
    # SHAKE-256 / 8 bytes / little-endian / mod 256.
    body = (
        spec.DOMAIN
        + bytes([len(CONTEXT)])
        + CONTEXT
        + SIGNATURE[:2]
        + PUBLIC
        + MESSAGE
    )
    raw = hashlib.shake_256(body).digest(8)
    expected_c = int.from_bytes(raw, "little") % spec.ORDER
    assert expected_c == 172
    accepted = verify(PUBLIC, MESSAGE, SIGNATURE, CONTEXT)
    assert accepted["challenge"] == expected_c


def test_spec257_strict_compression_rules() -> None:
    # y must be strictly below the modulus (y == 257 is rejected).
    with pytest.raises(ValueError):
        spec.decode_point(b"\x01\x01")
    # x == 0 with the sign bit set is non-canonical.
    with pytest.raises(ValueError):
        spec.decode_point(b"\x80\x01")
    # Wrong length / type.
    with pytest.raises(ValueError):
        spec.decode_point(b"\x00")
    with pytest.raises(ValueError):
        spec.decode_point("0001")  # type: ignore[arg-type]

    # Every one of the 256 affine curve points round-trips compression and
    # satisfies the curve equation.
    points = []
    for y in range(spec.P):
        den = (1 + spec.D * y * y) % spec.P
        rhs = (y * y - 1) * pow(den, -1, spec.P) % spec.P
        if rhs == 0:
            points.append((0, y))  # the two x == 0 points: (0, 1), (0, 256)
            continue
        # _sqrt raises on a non-residue; skip those y values via Legendre.
        if pow(rhs, (spec.P - 1) // 2, spec.P) != 1:
            continue
        r = spec._sqrt(rhs)
        points.append((r, y))
        if r != 0:
            points.append(((-r) % spec.P, y))
    assert len(points) == 256
    for pt in points:
        assert spec.on_curve(pt)
        assert spec.decode_point(spec.encode_point(pt)) == pt


def test_spec257_small_order_keys_rejected() -> None:
    blobs = {
        b"\x00\x01": 1,   # identity
        b"\x01\x00": 2,   # (0, 256)
        b"\x00\x00": 4,   # (16, 0)
        b"\x80\x00": 4,   # (241, 0)
        b"\x80\x10": 8,   # (1, 16)
        b"\x80\xf1": 8,   # (1, 241)
        b"\x00\x10": 8,   # (256, 16)
        b"\x00\xf1": 8,   # (256, 241)
    }
    for blob, order in blobs.items():
        point = spec.decode_point(blob)
        assert spec.mul(order, point) == (0, 1)
        assert spec.mul(8, point) == (0, 1)
        if order == 8:
            # A bare cofactor-4 check would let these through.
            assert spec.mul(4, point) != (0, 1)
        result = verify(blob, MESSAGE, SIGNATURE, CONTEXT)
        assert (result["stage"], result["reason"]) == ("key", "small_order_key")
        assert result["stages"] == spec.STAGES[:3]


def test_spec257_context_and_scalar_windows(monkeypatch) -> None:
    with pytest.raises(ValueError):
        spec.sign(SEED, MESSAGE, b"x" * 17)

    long_ctx = b"y" * 17
    refused = verify(PUBLIC, MESSAGE, SIGNATURE, long_ctx)
    assert (refused["stage"], refused["reason"]) == ("context", "bad_context")
    assert refused["stages"] == spec.STAGES[:2]

    ctx16 = b"y" * 16
    sig16 = spec.sign(SEED, MESSAGE, ctx16)
    assert verify(PUBLIC, MESSAGE, sig16, ctx16)["state"] == "accepted"

    # Strict scalar ceiling: s == ORDER is a scalar-stage rejection.  The wire
    # byte cannot reach 256 for ORDER == 256, so lower the ceiling temporarily.
    monkeypatch.setattr(spec, "ORDER", SIGNATURE[2])
    refused = verify(PUBLIC, MESSAGE, SIGNATURE, CONTEXT)
    assert (refused["stage"], refused["reason"]) == ("scalar", "bad_scalar")
    assert refused["stages"] == spec.STAGES[:4]
    monkeypatch.undo()

    # In-range but wrong scalar reaches the verdict and fails the equation.
    assert verify(PUBLIC, MESSAGE, SIGNATURE[:2] + b"\x31", CONTEXT)["reason"] == "bad_signature"
    assert verify(PUBLIC, MESSAGE, SIGNATURE[:2] + b"\xff", CONTEXT)["reason"] == "bad_signature"


def test_spec257_tamper_matrix_and_book_atomicity() -> None:
    # All these tamper cases are verified non-colliding for the pinned vector.
    tampered = [
        dict(ctx=b"other"),
        dict(ctx=b"ctx "),
        dict(msg=b"hell0"),
        dict(msg=b"hallo"),
        dict(pub=b"\x80\x0a"),  # public_key(seed-two), full-order key
    ]
    for case in tampered:
        state = spec.new_state()
        pub = case.get("pub", PUBLIC)
        msg = case.get("msg", MESSAGE)
        ctx = case.get("ctx", CONTEXT)
        result = verify(pub, msg, SIGNATURE, ctx, state)
        assert result["state"] == "rejected"
        assert result["reason"] == "bad_signature"
        assert state == {"used": [], "count": 0}

    # Flipping the scalar byte breaks the equation and leaves the book empty.
    forged = SIGNATURE[:2] + bytes([SIGNATURE[2] ^ 0x01])
    fresh = spec.new_state()
    assert verify(PUBLIC, MESSAGE, forged, CONTEXT, fresh)["reason"] == "bad_signature"
    assert fresh == {"used": [], "count": 0}

    # A bad-length signature is a parse failure and never reaches later stages.
    state = spec.new_state()
    bad = verify(PUBLIC, MESSAGE, SIGNATURE[:2], CONTEXT, state)
    assert (bad["stage"], bad["reason"], bad["stages"]) == ("parse", "bad_encoding", ["parse"])
    assert state == {"used": [], "count": 0}

    # Long context + small-order key: context stage wins (ordering).
    state = spec.new_state()
    early = verify(b"\x80\x00", MESSAGE, SIGNATURE, b"y" * 17, state)
    assert (early["stage"], early["reason"]) == ("context", "bad_context")
    assert state == {"used": [], "count": 0}


def test_spec257_replay_and_counter() -> None:
    state = spec.new_state()
    first = verify(PUBLIC, MESSAGE, SIGNATURE, CONTEXT, state)
    assert first["state"] == "accepted"
    assert state["count"] == 1 and len(state["used"]) == 1

    replay = verify(PUBLIC, MESSAGE, SIGNATURE, CONTEXT, state)
    assert (replay["stage"], replay["reason"]) == ("verdict", "replay_signature")
    assert state["count"] == 1 and len(state["used"]) == 1

    # A second, distinct valid signature registers a second digest and count.
    other_sig = spec.sign(b"seed-two", b"payload", b"")
    other_pub = spec.encode_point(spec.public_key(b"seed-two"))
    second = verify(other_pub, b"payload", other_sig, b"", state)
    assert second["state"] == "accepted"
    assert state["count"] == 2 and len(state["used"]) == 2


@pytest.mark.parametrize("seed,msg,ctx", [
    (b"seed-one", b"hello", b"ctx"),
    (b"seed-two", b"payload", b""),
    (b"seed-three", b"x", b"1234"),
    (b"edge", b"", b""),
    (b"edge", b"a", b"z" * 16),
    (b"another-seed", b"long message with spaces", b"\x00\x01binary"),
])
def test_spec257_sign_verify_sweep(seed, msg, ctx) -> None:
    signature = spec.sign(seed, msg, ctx)
    assert len(signature) == 3 and signature[2] < spec.ORDER
    pub = spec.encode_point(spec.public_key(seed))
    state = spec.new_state()
    result = verify(pub, msg, signature, ctx, state)
    assert result["state"] == "accepted", result
    assert state["count"] == 1
    # A low-bit scalar mutation changes the scalar residue modulo the base
    # order 64 and must break the equation.  (Flipping bit 7 changes s by
    # 128 == 0 mod 64, which is a no-op on this toy subgroup by construction.)
    tampered = signature[:2] + bytes([signature[2] ^ 0x01])
    assert verify(pub, msg, tampered, ctx, spec.new_state())["state"] == "rejected"

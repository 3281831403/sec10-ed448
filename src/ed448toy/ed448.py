"""A toy Ed448 style signature desk over a tiny twisted Edwards curve.

Workspace instantiation (the parameters pinned by tests/test_public.py)
-----------------------------------------------------------------------
The curve is -x^2 + y^2 = 1 + 17 x^2 y^2 over the field 1009, with scalar
modulus / base order 250 and cofactor 4; the base point has order 250.
Points are compressed to two big-endian bytes: the y coordinate in the low
fifteen bits with the parity of x folded into bit fifteen.

The task letter (README.md) specifies the same protocol family on the
canonical 257/3/256/64 toy curve; that exact instantiation lives in
``ed448toy.spec257`` with its own conformance tests.  This module is the
repaired desk for the 1009 workspace vectors.

A signature is three bytes: the compressed R point and the scalar s below
the scalar modulus.  Verification walks five ordered stages -- parse,
context, key, scalar, verdict -- and the replay book is written only when
the equation holds and the signature digest has not been consumed.
"""

from __future__ import annotations

import hashlib

ERROR = "invalid ed448 signature"

P = 1009
D = 17
H = 4
ORDER = 250
BX = 452
BY = 677
BASE = (BX, BY)
SIGN_BIT = 15
SIGN_BIT_MASK = (1 << SIGN_BIT) - 1  # 0x7fff: low fifteen bits hold y
SIG_LEN = 3
MAX_CONTEXT = 16
DOMAIN = b"SigEd448"
STAGES = ["parse", "context", "key", "scalar", "verdict"]


def parameters():
    """Curve, encoding and stage constants."""
    return {
        "p": P,
        "d": D,
        "cofactor": H,
        "order": ORDER,
        "base": BASE,
        "sign_bit": SIGN_BIT,
        "signature_len": SIG_LEN,
        "max_context": MAX_CONTEXT,
        "domain": DOMAIN,
        "stages": list(STAGES),
    }


def _inverse(value):
    return pow(value % P, -1, P)


def _sqrt(value):
    """Square root modulo P through Tonelli and Shanks."""
    value %= P
    if value == 0:
        return 0
    if pow(value, (P - 1) // 2, P) != 1:
        raise ValueError(ERROR)
    q = P - 1
    s = 0
    while q % 2 == 0:
        q //= 2
        s += 1
    z = 3
    while pow(z, (P - 1) // 2, P) != P - 1:
        z += 1
    m = s
    c = pow(z, q, P)
    t = pow(value, q, P)
    root = pow(value, (q + 1) // 2, P)
    while t != 1:
        i = 0
        probe = t
        while probe != 1:
            probe = probe * probe % P
            i += 1
        step = pow(c, 1 << (m - i - 1), P)
        root = root * step % P
        c = step * step % P
        t = t * c % P
        m = i
    return root


def add(point_one, point_two):
    """Unified twisted Edwards addition; (0, 1) is the identity."""
    x1, y1 = point_one
    x2, y2 = point_two
    shared = D * x1 * x2 * y1 * y2 % P
    x3 = (x1 * y2 + y1 * x2) * _inverse(1 + shared) % P
    y3 = (y1 * y2 + x1 * x2) * _inverse(1 - shared) % P
    return (x3, y3)


def mul(scalar, point):
    """Double and add over the Edwards curve."""
    if not isinstance(scalar, int) or isinstance(scalar, bool) or scalar < 0:
        raise ValueError(ERROR)
    result = (0, 1)
    addend = point
    while scalar:
        if scalar & 1:
            result = add(result, addend)
        addend = add(addend, addend)
        scalar >>= 1
    return result


def encode_point(point):
    """Two byte compression with the parity of x in the top bit."""
    x, y = point
    if not 0 <= x < P or not 0 <= y < P:
        raise ValueError(ERROR)
    return (y | ((x & 1) << SIGN_BIT)).to_bytes(2, "big")


def decode_point(blob):
    """Strict decompression, rejecting non-canonical words."""
    if not isinstance(blob, (bytes, bytearray)) or len(blob) != 2:
        raise ValueError(ERROR)
    word = int.from_bytes(bytes(blob), "big")
    sign = (word >> SIGN_BIT) & 1
    y = word & SIGN_BIT_MASK
    if y >= P:
        raise ValueError(ERROR)
    if (D * y * y + 1) % P == 0:
        raise ValueError(ERROR)
    value = (y * y - 1) * _inverse(D * y * y + 1) % P
    if value == 0:
        # x is zero; its parity is zero, so the folded sign bit must be clear.
        if sign != 0:
            raise ValueError(ERROR)
        return (0, y)
    root = _sqrt(value)
    if (root & 1) != sign:
        root = (P - root) % P
    if (root & 1) != sign:
        raise ValueError(ERROR)
    return (root, y)


def _hash_scalar(data):
    """Eight SHAKE bytes read little endian and reduced modulo the order."""
    digest = hashlib.shake_256(bytes(data)).digest(8)
    return int.from_bytes(digest, "little") % ORDER


def _secret_scalar(seed):
    """Clamped secret scalar derived from a seed.

    The low byte is clamped to a multiple of four (mask 0xfc) and the top
    byte carries the Ed448-style fixed bits; the resulting little-endian
    integer is reduced modulo ORDER.
    """
    if not isinstance(seed, (bytes, bytearray)) or not seed:
        raise ValueError(ERROR)
    digest = bytearray(hashlib.shake_256(b"expand|" + bytes(seed)).digest(8))
    digest[0] &= 0xFC
    digest[7] &= 0x7F
    digest[7] |= 0x40
    value = int.from_bytes(bytes(digest), "little") % ORDER
    return value or 1


def public_key(seed):
    """Public point for a seed."""
    return mul(_secret_scalar(seed), BASE)


def _challenge(public_blob, signature_blob, message, context):
    """c = H( DOMAIN || len(ctx) || ctx || R_enc || P_enc || message ).

    ``signature_blob`` may be either the two-byte R encoding (as produced by
    ``sign``) or the full three-byte signature (as passed by
    ``open_signature``); only its first two bytes are the random-point
    encoding.
    """
    body = (
        DOMAIN
        + bytes([len(context)])
        + bytes(context)
        + bytes(signature_blob[:2])
        + bytes(public_blob)
        + bytes(message)
    )
    return _hash_scalar(body)


def sign(seed, message, context=b""):
    """Three byte signature over the message and the context."""
    if not isinstance(message, (bytes, bytearray)):
        raise ValueError(ERROR)
    if not isinstance(context, (bytes, bytearray)) or len(context) > MAX_CONTEXT:
        raise ValueError(ERROR)
    scalar = _secret_scalar(seed)
    public = mul(scalar, BASE)
    public_blob = encode_point(public)
    nonce = _hash_scalar(b"nonce|" + bytes(seed) + bytes(message) + bytes(context))
    r_point = mul(nonce, BASE)
    signature_blob = encode_point(r_point)
    challenge = _challenge(public_blob, signature_blob, bytes(message), bytes(context))
    s = (nonce + challenge * scalar) % ORDER
    return signature_blob + bytes([s])


def new_state():
    """Signatures already consumed."""
    return {"used": [], "count": 0}


def _rejection(result, stage, reason, stages):
    result["state"] = "rejected"
    result["stage"] = stage
    result["reason"] = reason
    result["stages"] = list(stages)
    return result


def open_signature(state, public_blob, message, signature_blob, context=b""):
    """Five ordered stages; the replay book moves only on success."""
    result = {
        "state": "rejected",
        "stage": "parse",
        "reason": "bad_encoding",
        "stages": ["parse"],
        "point": None,
        "challenge": None,
        "digest": None,
    }
    if not isinstance(state, dict) or not isinstance(state.get("used"), list):
        raise ValueError(ERROR)
    if not isinstance(message, (bytes, bytearray)):
        return _rejection(result, "parse", "bad_encoding", STAGES[:1])

    # Stage 1 -- parse: fixed length and strict decompression of R and P.
    try:
        signature = bytes(signature_blob)
        if len(signature) != SIG_LEN:
            raise ValueError(ERROR)
        r_point = decode_point(signature[:2])
        public = decode_point(public_blob)
        s = signature[2]
    except (TypeError, ValueError):
        return _rejection(result, "parse", "bad_encoding", STAGES[:1])

    # Stage 2 -- context: byte string no longer than MAX_CONTEXT.
    if not isinstance(context, (bytes, bytearray)) or len(context) > MAX_CONTEXT:
        return _rejection(result, "context", "bad_context", STAGES[:2])

    # Stage 3 -- key: cofactor multiplication must not be the identity, and
    # order-2/4/8 small-order points are rejected outright.
    try:
        if mul(H, public) == (0, 1) or mul(8, public) == (0, 1):
            return _rejection(result, "key", "small_order_key", STAGES[:3])
    except ValueError:
        return _rejection(result, "key", "small_order_key", STAGES[:3])

    # Stage 4 -- scalar: strictly below the order.
    if not isinstance(s, int) or isinstance(s, bool) or s >= ORDER:
        return _rejection(result, "scalar", "bad_scalar", STAGES[:4])

    # Stage 5 -- verdict: challenge and equation, then the replay check.
    try:
        challenge = _challenge(public_blob, signature, bytes(message), bytes(context))
        left = mul(s, BASE)
        right = add(r_point, mul(challenge, public))
    except ValueError:
        return _rejection(result, "verdict", "bad_signature", STAGES[:5])

    if left != right:
        return _rejection(result, "verdict", "bad_signature", STAGES[:5])

    digest = hashlib.sha256(signature + bytes(public_blob) + bytes(context)).digest()
    if digest in state["used"]:
        return _rejection(result, "verdict", "replay_signature", STAGES[:5])

    # Commit only after every check passes.
    state["used"].append(digest)
    state["count"] = state.get("count", 0) + 1
    result["state"] = "accepted"
    result["stage"] = "verdict"
    result["reason"] = ""
    result["stages"] = list(STAGES)
    result["point"] = public
    result["challenge"] = challenge
    result["digest"] = digest
    return result

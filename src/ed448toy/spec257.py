"""Toy Ed448-style signature desk over a tiny twisted Edwards curve.

Spec (the task contract)
------------------------
Curve:  -x^2 + y^2 = 1 + 3 x^2 y^2   over F_257   (twisted Edwards a = -1, d = 3)
Group order 256 = cofactor 4 * base order 64.  The chosen base point has
order exactly 64.

Point compression into two bytes (big-endian 16-bit word):
    bits  0..14 : y coordinate (canonical field element, 0 <= y < 257)
    bit      15 : parity of the canonical x coordinate (x & 1)
Decompression is strict: y must be smaller than the modulus, the word must
yield a curve point, and when x == 0 the sign bit must be zero.

A signature is exactly three bytes: the two-byte compressed random point R
followed by the scalar s, which must satisfy 0 <= s < ORDER (256).

Acceptance walks five ordered stages -- parse, context, key, scalar, verdict.
A stage failure returns the stage reached and the list of stage names walked
so far; the signature book (used digests + count) is touched only after the
verification equation and the replay check both succeed.
"""

from __future__ import annotations

import hashlib

ERROR = "invalid ed448 signature"

# --- Domain parameters (task specification) ---------------------------------
P = 257          # field modulus
D = 3            # twisted Edwards d coefficient
H = 4            # cofactor
ORDER = 256      # group order; challenge reduction modulus; scalar ceiling
BASE_ORDER = 64  # order of BASE
BX = 130         # a point of exact order 64 on the curve
BY = 10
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
        "base_order": BASE_ORDER,
        "base": BASE,
        "sign_bit": SIGN_BIT,
        "signature_len": SIG_LEN,
        "max_context": MAX_CONTEXT,
        "domain": DOMAIN,
        "stages": list(STAGES),
    }


# --- Field / curve arithmetic ------------------------------------------------

def _inverse(value):
    return pow(value % P, -1, P)


def _sqrt(value):
    """Square root modulo the prime P (P = 257 == 1 mod 4) via Tonelli-Shanks."""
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
    z = 2
    while pow(z, (P - 1) // 2, P) != P - 1:
        z += 1
    c = pow(z, q, P)
    t = pow(value, q, P)
    root = pow(value, (q + 1) // 2, P)
    m = s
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
    """Unified twisted Edwards addition for a = -1, d = D; (0, 1) is identity."""
    x1, y1 = point_one
    x2, y2 = point_two
    shared = D * x1 * x2 * y1 * y2 % P
    x3 = (x1 * y2 + y1 * x2) * _inverse(1 + shared) % P
    y3 = (y1 * y2 + x1 * x2) * _inverse(1 - shared) % P
    return (x3, y3)


def mul(scalar, point):
    """Double-and-add scalar multiplication."""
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


def on_curve(point):
    """True iff the affine point satisfies the curve equation modulo P."""
    x, y = point
    return (y * y - x * x - (1 + D * x * x * y * y)) % P == 0


# --- Compression -------------------------------------------------------------

def encode_point(point):
    """Compress a point to two big-endian bytes: y in the low 15 bits, x parity in bit 15."""
    x, y = point
    if not isinstance(x, int) or isinstance(x, bool) or not isinstance(y, int) or isinstance(y, bool):
        raise ValueError(ERROR)
    if not 0 <= x < P or not 0 <= y < P:
        raise ValueError(ERROR)
    word = y | ((x & 1) << SIGN_BIT)
    return word.to_bytes(2, "big")


def decode_point(blob):
    """Strict decompression of a two-byte compressed point.

    Raises ValueError for wrong length/type, y >= P, an undefined curve
    denominator, a non-residue, or x == 0 with the sign bit set.
    """
    if not isinstance(blob, (bytes, bytearray)) or len(blob) != 2:
        raise ValueError(ERROR)
    word = int.from_bytes(bytes(blob), "big")
    sign = (word >> SIGN_BIT) & 1
    y = word & SIGN_BIT_MASK
    if y >= P:
        raise ValueError(ERROR)
    denominator = (D * y * y + 1) % P
    if denominator == 0:
        raise ValueError(ERROR)
    # -x^2 + y^2 = 1 + D x^2 y^2  =>  x^2 = (y^2 - 1) / (1 + D y^2)
    value = (y * y - 1) * _inverse(denominator) % P
    if value == 0:
        # x is exactly zero; its parity is zero, so the sign bit must be clear.
        if sign != 0:
            raise ValueError(ERROR)
        return (0, y)
    root = _sqrt(value)
    if (root & 1) != sign:
        root = (P - root) % P
    if (root & 1) != sign:
        raise ValueError(ERROR)
    point = (root, y)
    if not on_curve(point):
        raise ValueError(ERROR)
    return point


# --- Challenge / key derivation ---------------------------------------------

def _hash_scalar(data):
    """SHAKE-256, eight bytes read little-endian, reduced modulo the group order."""
    digest = hashlib.shake_256(bytes(data)).digest(8)
    return int.from_bytes(digest, "little") % ORDER


def _secret_scalar(seed):
    """Deterministic full-order secret scalar derived from a seed.

    The seed is expanded with SHAKE-256.  The scalar is taken modulo the base
    order and made odd so that the corresponding public key lies in the
    order-64 subgroup (never in the order <= 8 small-order set).
    """
    if not isinstance(seed, (bytes, bytearray)) or not seed:
        raise ValueError(ERROR)
    digest = hashlib.shake_256(b"expand|" + bytes(seed)).digest(8)
    value = int.from_bytes(digest, "little") % BASE_ORDER
    if value == 0:
        value = 1
    if value % 2 == 0:
        value = value + 1 if value < BASE_ORDER - 1 else value - 1
    return value


def public_key(seed):
    """Public point for a seed: sk * BASE."""
    return mul(_secret_scalar(seed), BASE)


def _challenge(public_blob, r_blob, message, context):
    """Challenge c = H( DOMAIN || len(ctx) || ctx || R_enc || P_enc || msg ).

    The eight SHAKE bytes are interpreted little-endian and reduced modulo the
    group order.  Field order is part of the contract: swapping R and P or
    dropping the context would make challenges (and therefore signatures)
    incompatible between implementations.
    """
    body = (
        DOMAIN
        + bytes([len(context)])
        + bytes(context)
        + bytes(r_blob[:2])
        + bytes(public_blob)
        + bytes(message)
    )
    return _hash_scalar(body)


# --- Signing (the reference desk's own issuer) ------------------------------

def sign(seed, message, context=b""):
    """Issue a fixed three-byte signature: compressed R + one-byte scalar s."""
    if not isinstance(message, (bytes, bytearray)):
        raise ValueError(ERROR)
    if not isinstance(context, (bytes, bytearray)) or len(context) > MAX_CONTEXT:
        raise ValueError(ERROR)
    scalar = _secret_scalar(seed)
    public = mul(scalar, BASE)
    public_blob = encode_point(public)
    nonce = _hash_scalar(b"nonce|" + bytes(seed) + bytes(message) + bytes(context))
    r_point = mul(nonce, BASE)
    r_blob = encode_point(r_point)
    challenge = _challenge(public_blob, r_blob, bytes(message), bytes(context))
    s = (nonce + challenge * scalar) % ORDER
    if not 0 <= s < ORDER:  # pragma: no cover - modulo guarantees this
        raise ValueError(ERROR)
    return r_blob + bytes([s])


# --- Signature book ----------------------------------------------------------

def new_state():
    """Fresh replay book: consumed signature digests and acceptance counter."""
    return {"used": [], "count": 0}


def _rejection(result, stage, reason, stages):
    result["state"] = "rejected"
    result["stage"] = stage
    result["reason"] = reason
    result["stages"] = list(stages)
    return result


def open_signature(state, public_blob, message, signature_blob, context=b""):
    """Walk the five acceptance stages and verify one three-byte signature.

    Returns the result dict.  The replay book is mutated only on a fully
    verified, non-replayed signature; every rejection leaves ``state``
    untouched.
    """
    result = {
        "state": "rejected",
        "stage": STAGES[0],
        "reason": "bad_encoding",
        "stages": [STAGES[0]],
        "point": None,
        "challenge": None,
        "digest": None,
    }

    if not isinstance(state, dict) or not isinstance(state.get("used"), list):
        raise ValueError(ERROR)
    if not isinstance(message, (bytes, bytearray)):
        return _rejection(result, STAGES[0], "bad_encoding", STAGES[:1])

    # Stage 1: parse -- exact length and strict decompression of both points.
    try:
        signature = bytes(signature_blob)
        if len(signature) != SIG_LEN:
            raise ValueError(ERROR)
        r_point = decode_point(signature[:2])
        public = decode_point(public_blob)
        s = signature[2]
    except (TypeError, ValueError):
        return _rejection(result, STAGES[0], "bad_encoding", STAGES[:1])

    # Stage 2: context -- byte string no longer than MAX_CONTEXT.
    if not isinstance(context, (bytes, bytearray)) or len(context) > MAX_CONTEXT:
        return _rejection(result, STAGES[1], "bad_context", STAGES[:2])

    # Stage 3: public key -- cofactor multiplication must not be identity,
    # and every order-1/2/4/8 small-order point is banned outright.
    try:
        if mul(H, public) == (0, 1) or mul(8, public) == (0, 1):
            return _rejection(result, STAGES[2], "small_order_key", STAGES[:3])
    except ValueError:
        return _rejection(result, STAGES[2], "small_order_key", STAGES[:3])

    # Stage 4: scalar -- strictly below the group order.  The wire scalar is a
    # single byte so ORDER == 256 makes this hold for every canonical blob;
    # the check stays explicit because it is a named acceptance stage.
    if not isinstance(s, int) or isinstance(s, bool) or s >= ORDER:
        return _rejection(result, STAGES[3], "bad_scalar", STAGES[:4])

    # Stage 5: verdict -- challenge and Schnorr-style equation, then replay.
    try:
        challenge = _challenge(public_blob, signature[:2], bytes(message), bytes(context))
        left = mul(s, BASE)
        right = add(r_point, mul(challenge, public))
    except ValueError:
        return _rejection(result, STAGES[4], "bad_signature", STAGES[:5])

    if left != right:
        return _rejection(result, STAGES[4], "bad_signature", STAGES[:5])

    # The equation holds; only now compute the registered signature summary.
    digest = hashlib.sha256(
        signature + bytes(public_blob) + bytes(context) + bytes(message)
    ).digest()
    if digest in state["used"]:
        return _rejection(result, STAGES[4], "replay_signature", STAGES[:5])

    # Commit point: register the digest and bump the counter exactly once.
    state["used"].append(digest)
    state["count"] = state.get("count", 0) + 1

    result["state"] = "accepted"
    result["stage"] = STAGES[4]
    result["reason"] = ""
    result["stages"] = list(STAGES)
    result["point"] = public
    result["challenge"] = challenge
    result["digest"] = digest
    return result

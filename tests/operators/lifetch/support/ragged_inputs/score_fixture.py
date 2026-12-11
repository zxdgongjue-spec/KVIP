"""Deterministic Q4 indexer inputs. Token IDs are zero-based within the request."""

import operator

import numpy as np


TOPK = 2048
PAGE = 128
HEADS = 32
DIM = 128
QUERIES = 4
_WINNER_LEVELS = np.array(
    [16, 18, 20, 22, 24, 26, 28, 30, 32, 36, 40, 44, 48, 52, 56, 60, 64],
    dtype=np.int8,
)


def visible_lengths(length):
    """Q1 through Q4 see the four successive causal prefixes ending at length."""
    length = operator.index(length)
    if not 0 <= length <= np.iinfo(np.int32).max:
        raise ValueError("length must be a nonnegative int32")
    return np.maximum(0, length - np.arange(3, -1, -1, dtype=np.int64)).astype(np.int32)


def make_row(length: int, seed: int):
    """Return integer K[:, :4] and four ascending arrays of logical winner IDs."""
    visible = visible_lengths(length)
    rng = np.random.Generator(np.random.PCG64(seed))
    k4 = rng.integers(0, 16, size=(length, QUERIES), dtype=np.int8)
    # Sample the common 75% once from the shortest visible prefix. Other
    # winners are independent per Q and may overlap by chance.
    shared = rng.choice(visible[0], size=min(3 * TOPK // 4, visible[0]), replace=False)
    available = np.ones(length, dtype=bool)
    available[shared] = False
    winners = []
    for q, end in enumerate(visible):
        count = min(TOPK, end)
        if end <= TOPK:
            ids = np.arange(end, dtype=np.int32)
        else:
            extra = rng.choice(np.flatnonzero(available[:end]), count - len(shared), replace=False)
            ids = np.sort(np.concatenate((shared, extra))).astype(np.int32)
        k4[ids, q] = rng.choice(_WINNER_LEVELS, count)
        # Strong future scores make accidental non-causal selection observable.
        k4[end:, q] = 96
        winners.append(ids)
    return k4, winners


def decode_e4m3fn(raw):
    """Decode raw FP8 E4M3FN bits to float32 without a framework dependency."""
    raw = np.asarray(raw)
    if raw.dtype != np.uint8:
        raise TypeError("FP8 data must contain uint8 bit patterns")
    exponent = (raw >> 3) & 15
    fraction = (raw & 7).astype(np.float32)
    values = np.where(
        exponent == 0, fraction / 512,
        np.ldexp(1 + fraction / 8, exponent.astype(np.int16) - 7),
    )
    return np.where((raw & 127) == 127, np.nan, np.where(raw & 128, -values, values))


# Positive integer data used by this fixture fit in int8. A missing FP8
# representation stays -1 so that encoding fails instead of rounding silently.
_INTEGER_BITS = np.full(128, -1, dtype=np.int16)
for _code, _value in enumerate(decode_e4m3fn(np.arange(127, dtype=np.uint8))):
    if _value < len(_INTEGER_BITS) and float(_value).is_integer():
        _INTEGER_BITS[int(_value)] = _code


def encode_e4m3fn(values):
    """Encode exact, nonnegative integer fixture levels as raw FP8 bytes."""
    values = np.asarray(values)
    if values.dtype.kind not in "ui" or np.any(values < 0) or np.any(values >= len(_INTEGER_BITS)):
        raise ValueError("fixture levels must be integers in [0, 127]")
    bits = _INTEGER_BITS[values]
    if np.any(bits < 0):
        raise ValueError("fixture level is not exactly representable in E4M3FN")
    return bits.astype(np.uint8)


def _query_operands():
    query = np.zeros((1, QUERIES, HEADS, DIM), dtype=np.uint8)
    for q in range(QUERIES):
        query[0, q, :, q] = 0x38  # E4M3FN(1)
    weights = np.full((1, QUERIES, HEADS), 1 / HEADS, dtype=np.float32)
    return {
        "query": query,
        "weights": weights,
        "weights_bf16": (weights.view(np.uint32) >> 16).astype(np.uint16),
        "query_scale": np.ones_like(weights),
    }


def materialize(length: int, seed: int):
    """Expand a row into BSND query and PA_BSND key arrays for a single request.

    query/key contain FP8 bytes. weights_bf16 contains BF16 bits and weights
    gives their numerical float32 values. Page padding has zero-valued keys.
    """
    k4, _ = make_row(length, seed)
    pages = (length + PAGE - 1) // PAGE
    key = np.zeros((pages, PAGE, 1, DIM), dtype=np.uint8)
    key.reshape(pages * PAGE, DIM)[:length, :QUERIES] = encode_e4m3fn(k4)
    return {
        **_query_operands(),
        "key": key,
        "key_scale": np.ones((pages, PAGE, 1), dtype=np.float32),
        "block_table": np.arange(pages, dtype=np.int32)[None, :],
        "visible_lengths": visible_lengths(length),
    }


def validate_row(k4, winners, *, operands=None):
    """Recompute scores and cutoff sets from FP8/BF16 data; return verified IDs.

    Pass materialize()'s result as operands to check the actual dense K layout
    and scales too. Otherwise validate the equivalent four-column encoding.
    """
    k4 = np.asarray(k4)
    if k4.dtype != np.int8 or k4.ndim != 2 or k4.shape[1] != QUERIES or len(winners) != QUERIES:
        raise ValueError("expected [length, 4] int8 key columns and four winner arrays")
    length = len(k4)
    visible = visible_lengths(length)
    if operands is None:
        operands = _query_operands()
        keys = decode_e4m3fn(encode_e4m3fn(k4))
        key_scale = 1
    else:
        dense = operands["key"].reshape(-1, DIM)
        if (len(dense) < length or np.any(dense[length:]) or np.any(dense[:length, QUERIES:])
                or not np.array_equal(visible, operands["visible_lengths"])):
            raise AssertionError("unexpected key padding, feature columns or visibility")
        keys = decode_e4m3fn(dense[:length, :QUERIES])
        key_scale = operands["key_scale"].reshape(-1)[:length]
    query = decode_e4m3fn(operands["query"][0])
    weights = (operands["weights_bf16"].astype(np.uint32) << 16).view(np.float32)[0]
    weights = weights * operands["query_scale"][0]
    if not np.array_equal(keys, k4):
        raise AssertionError("decoded FP8 keys differ from compact integer levels")
    verified = []
    for q, end in enumerate(visible):
        # All heads in a query share one decoded vector. Group identical heads
        # to evaluate sum_h(weight_h * ReLU(dot(q_h, k))) without an LxH matrix.
        heads, groups = np.unique(query[q, :, :QUERIES], axis=0, return_inverse=True)
        scores = np.zeros(length, dtype=np.float32)
        for group, head in enumerate(heads):
            dots = np.einsum("td,d->t", keys, head)
            scores += weights[q, groups == group].sum() * np.maximum(dots, 0)
        scores *= key_scale
        if not np.array_equal(scores, k4[:, q]):
            raise AssertionError(f"Q{q + 1} decoded indexer scores differ from compact scores")
        if end <= TOPK:
            ids = np.arange(end, dtype=np.int32)
        else:
            order = np.argpartition(scores[:end], end - TOPK)
            below, top = order[:-TOPK], order[-TOPK:]
            if scores[below].max() >= scores[top].min():
                raise AssertionError(f"Q{q + 1} has a tied TopK cutoff")
            ids = np.sort(top).astype(np.int32)
        if not np.array_equal(ids, winners[q]):
            raise AssertionError(f"Q{q + 1} selected IDs differ from the independent oracle")
        verified.append(ids)
    return verified

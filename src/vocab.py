"""
The toy vocabulary used by the training runs.

Decision D4/D5 is English only, with a vocabulary taken from a real tokenizer
rather than invented, so the byte strings stay realistic. cl100k_base's ids are
roughly ordered by merge frequency, so the low ids are the common pieces of
English — which is what we want a few thousand of.

Every measurement records which vocabulary produced it. Swapping in the V5
vocabulary when it is available is a change to this file and nothing else.
"""

from __future__ import annotations

import functools

ENCODING = "cl100k_base"


@functools.lru_cache(maxsize=8)
def toy_vocab(size: int = 4096, max_bytes: int = 32, encoding: str = ENCODING) -> tuple[bytes, ...]:
    """The first `size` decodable entries of `encoding` that fit the byte window.

    Returned as a tuple so it can be cached and so callers cannot mutate it.
    Index i in this list is the token id the toy model uses.
    """
    import tiktoken

    enc = tiktoken.get_encoding(encoding)
    out: list[bytes] = []
    for i in range(enc.n_vocab):
        if len(out) >= size:
            break
        try:
            b = enc.decode_single_token_bytes(i)
        except Exception:
            continue
        if b and len(b) <= max_bytes:
            out.append(b)
    if len(out) < size:
        raise ValueError(f"only found {len(out)} usable entries, wanted {size}")
    return tuple(out)


@functools.lru_cache(maxsize=8)
def full_vocab(max_bytes: int | None = None, encoding: str = ENCODING) -> tuple[bytes, ...]:
    """Every decodable entry. Used for the codec measurements, not for training."""
    import tiktoken

    enc = tiktoken.get_encoding(encoding)
    out: list[bytes] = []
    for i in range(enc.n_vocab):
        try:
            b = enc.decode_single_token_bytes(i)
        except Exception:
            continue
        if not b:
            continue
        if max_bytes is None or len(b) <= max_bytes:
            out.append(b)
    return tuple(out)

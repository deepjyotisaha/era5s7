"""
The corpus and the toy vocabulary.

Decision D4/D5: English only, vocabulary taken from a real tokenizer rather
than invented, so the byte strings the codec sees are realistic.

Method: tokenize the corpus with cl100k_base, count how often each entry is
used, and keep the most frequent `size - 1`. Anything rarer becomes a single
unknown token. That gives a small vocabulary whose entries are real byte
strings and whose frequencies match the text the model will actually read.

The unknown rate is reported rather than hidden. It is the one place this
shortcut could distort a result, so it goes in the write-up.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
UNK = b"<unk>"


def build(size: int = 4096, corpus: str = "tinystories-valid.txt", val_frac: float = 0.1):
    """Returns (tokens, train_ids, val_ids, stats). Caches to data/."""
    cache = DATA / f"corpus_{size}.npz"
    meta = DATA / f"corpus_{size}.json"
    if cache.exists() and meta.exists():
        z = np.load(cache, allow_pickle=True)
        info = json.loads(meta.read_text(encoding="utf-8"))
        toks = [bytes(t) for t in z["tokens"]]
        return toks, z["train"], z["val"], info

    import tiktoken

    enc = tiktoken.get_encoding("cl100k_base")
    text = (DATA / corpus).read_text(encoding="utf-8").replace("<|endoftext|>", "\n\n")
    ids = enc.encode(text)

    counts = Counter(ids)
    keep = [i for i, _ in counts.most_common(size - 1)]
    keep_set = {i: n + 1 for n, i in enumerate(keep)}          # 0 is reserved for unknown

    tokens = [UNK] + [enc.decode_single_token_bytes(i) for i in keep]
    remapped = np.fromiter((keep_set.get(i, 0) for i in ids), dtype=np.int32, count=len(ids))

    n_unk = int((remapped == 0).sum())
    cut = int(len(remapped) * (1 - val_frac))
    train, val = remapped[:cut], remapped[cut:]

    lens = np.array([len(t) for t in tokens])
    info = {
        "corpus": corpus,
        "vocab_size": len(tokens),
        "total_tokens": len(remapped),
        "train_tokens": int(train.size),
        "val_tokens": int(val.size),
        "unknown_tokens": n_unk,
        "unknown_pct": round(100 * n_unk / len(remapped), 3),
        "distinct_tokens_in_corpus": len(counts),
        "coverage_pct": round(100 * (1 - n_unk / len(remapped)), 3),
        "token_bytes_mean": round(float(lens.mean()), 2),
        "token_bytes_max": int(lens.max()),
        "tokenizer": "cl100k_base",
    }

    DATA.mkdir(exist_ok=True)
    np.savez_compressed(cache, tokens=np.array([np.frombuffer(t, dtype=np.uint8) for t in tokens],
                                               dtype=object), train=train, val=val)
    meta.write_text(json.dumps(info, indent=1), encoding="utf-8")
    return tokens, train, val, info


def batches(ids: np.ndarray, batch: int, block: int, rng: np.random.Generator):
    """Endless random windows."""
    import torch
    while True:
        start = rng.integers(0, len(ids) - block - 1, size=batch)
        x = np.stack([ids[s: s + block] for s in start])
        y = np.stack([ids[s + 1: s + block + 1] for s in start])
        yield torch.from_numpy(x).long(), torch.from_numpy(y).long()


if __name__ == "__main__":
    import io, sys
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    toks, tr, va, info = build()
    for k, v in info.items():
        print(f"  {k:26s} {v}")
    print("\n  longest entries:", sorted((len(t), t.decode('utf8','replace')) for t in toks)[-4:])
    print("  most frequent  :", [t.decode('utf8', 'replace') for t in toks[1:12]])

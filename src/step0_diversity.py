"""
Step 0 — how differently spelled are the words that actually compete?

For every position in a piece of ordinary English, GPT-2 gives a distribution
over what comes next. We take the words that are genuinely in play, and ask
what a byte head would do with that same distribution if it had to answer each
letter column independently.

Three things are computed per position, all exactly, none sampled:

  d          how many byte columns the live candidates disagree in
  KL         the coordination penalty: the divergence between the model's real
             distribution and the closest one a 32-independent-columns head can
             express. This is the quantity Section 7.3 names.
  leak       where the factorised distribution's confidence actually lands:
             on the intended words, on other real words, or on strings that
             are not words at all. The split from Section 12.3.

Nothing is trained. The model is a source of realistic distributions only.
"""

from __future__ import annotations

import io
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import tiktoken
import torch

from gpt2 import GPT2

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

END = 256                      # the end-of-word symbol; 0..255 are byte values
NUCLEUS = 0.90                 # candidates are the smallest set covering this much probability
K_MAX = 8                      # ...capped here, so "in play" stays honest
SEQ_LEN = 128
N_SEQ = 24
ROOT = Path(__file__).resolve().parent.parent


def build_symbols(enc, pos_dim):
    """(V, pos_dim) symbol table: bytes, then END, then END forever."""
    V = enc.n_vocab
    sym = np.full((V, pos_dim), END, dtype=np.int16)
    lens = np.zeros(V, dtype=np.int16)
    for i in range(V):
        try:
            b = enc.decode_single_token_bytes(i)
        except Exception:
            b = b""
        b = b[:pos_dim - 1]
        lens[i] = len(b)
        for p, bv in enumerate(b):
            sym[i, p] = bv
    return sym, lens


def analyse(probs, cand, sym, lens, by_first_byte, pos_dim):
    """One position. probs: (k,) over cand (already renormalised)."""
    L = int(lens[cand].max()) + 1                      # columns that can carry anything
    L = min(L, pos_dim)
    csym = sym[cand][:, :L]                            # (k, L)

    # column marginals over the live candidates
    m = np.zeros((L, END + 1))
    for j in range(L):
        np.add.at(m[j], csym[:, j], probs)

    d = int(sum(len(set(csym[:, j].tolist())) > 1 for j in range(L)))

    with np.errstate(divide="ignore"):
        logm = np.log(m)

    # q over the candidates themselves
    logq_c = logm[np.arange(L)[None, :], csym].sum(1)
    q_c = np.exp(logq_c)

    # KL( model || closest factorised ) — the coordination penalty, exactly
    kl = float(np.sum(probs * (np.log(probs) - logq_c)))

    # total factorised mass landing on *any* real vocabulary word.
    # a word whose first symbol is outside column 0's support has q = 0,
    # so only those need summing.
    support0 = np.nonzero(m[0])[0]
    pool = np.concatenate([by_first_byte[s] for s in support0]) if len(support0) else np.array([], int)
    if len(pool):
        psym = sym[pool][:, :L]
        logq_p = logm[np.arange(L)[None, :], psym].sum(1)
        mass_real = float(np.exp(logq_p).sum())
    else:
        mass_real = 0.0

    mass_cand = float(q_c.sum())
    return {
        "d": d,
        "k": len(cand),
        "kl": kl,
        "rule_predicts": float((d - 1) * np.log(len(cand))) if d >= 1 else 0.0,
        "mass_on_intended": mass_cand,
        "mass_on_other_real_words": max(mass_real - mass_cand, 0.0),
        "mass_on_non_words": max(1.0 - mass_real, 0.0),
        "top1": float(probs.max()),
    }


def main():
    enc = tiktoken.get_encoding("gpt2")
    model = GPT2(ROOT / "models" / "gpt2.safetensors")
    pos_dim = 24

    print("building the symbol table for 50,257 tokens ...")
    sym, lens = build_symbols(enc, pos_dim)
    by_first_byte = defaultdict(list)
    for i in range(enc.n_vocab):
        by_first_byte[int(sym[i, 0])].append(i)
    by_first_byte = {k: np.array(v) for k, v in by_first_byte.items()}

    text = (ROOT / "data" / "tinystories-valid.txt").read_text(encoding="utf-8")[:400_000]
    text = text.replace("<|endoftext|>", "\n\n")        # story separator, not a token we predict
    ids = enc.encode(text)[: SEQ_LEN * N_SEQ]
    seqs = torch.tensor(ids[: (len(ids) // SEQ_LEN) * SEQ_LEN]).view(-1, SEQ_LEN)[:N_SEQ]
    print(f"{seqs.shape[0]} sequences x {SEQ_LEN} tokens = {seqs.numel():,} positions")

    rows, examples = [], []
    for s in range(seqs.shape[0]):
        lg = model.logits(seqs[s: s + 1])[0]
        p_all = torch.softmax(lg, -1).numpy()
        for t in range(SEQ_LEN - 1):
            p = p_all[t]
            order = np.argsort(-p)
            csum = np.cumsum(p[order])
            k = int(np.searchsorted(csum, NUCLEUS) + 1)
            k = max(2, min(k, K_MAX))
            cand = order[:k]
            probs = p[cand] / p[cand].sum()
            r = analyse(probs, cand, sym, lens, by_first_byte, pos_dim)
            rows.append(r)
            if len(examples) < 6 and r["k"] >= 4 and 40 < t < 120:
                ctx = enc.decode(seqs[s, max(0, t - 7): t + 1].tolist())
                examples.append({
                    "context": ctx,
                    "candidates": [(enc.decode([int(c)]), round(float(pr), 3)) for c, pr in zip(cand, probs)],
                    **{kk: r[kk] for kk in ("d", "k", "kl", "mass_on_intended",
                                            "mass_on_other_real_words", "mass_on_non_words")},
                })
        print(f"  sequence {s+1}/{seqs.shape[0]}", end="\r")

    n = len(rows)
    kl = np.array([r["kl"] for r in rows])
    d = np.array([r["d"] for r in rows])
    top1 = np.array([r["top1"] for r in rows])
    mi = np.array([r["mass_on_intended"] for r in rows])
    mo = np.array([r["mass_on_other_real_words"] for r in rows])
    mn = np.array([r["mass_on_non_words"] for r in rows])

    def bucket(lo, hi):
        m = (top1 >= lo) & (top1 < hi)
        if m.sum() == 0:
            return None
        return {"range": f"{lo:.2f}-{hi:.2f}", "n": int(m.sum()), "share_pct": round(100 * m.mean(), 1),
                "mean_kl": round(float(kl[m].mean()), 3), "mean_d": round(float(d[m].mean()), 2),
                "mass_intended": round(float(mi[m].mean()), 3),
                "mass_other_real": round(float(mo[m].mean()), 3),
                "mass_non_words": round(float(mn[m].mean()), 3)}

    out = {
        "source": "GPT-2 small over TinyStories (English)",
        "positions": n,
        "nucleus": NUCLEUS, "k_max": K_MAX,
        "overall": {
            "mean_kl_nats": round(float(kl.mean()), 3),
            "median_kl_nats": round(float(np.median(kl)), 3),
            "mean_disagreeing_columns": round(float(d.mean()), 2),
            "pct_positions_d_ge_2": round(float((d >= 2).mean() * 100), 1),
            "pct_positions_d_le_1": round(float((d <= 1).mean() * 100), 1),
            "mean_mass_intended": round(float(mi.mean()), 3),
            "mean_mass_other_real": round(float(mo.mean()), 3),
            "mean_mass_non_words": round(float(mn.mean()), 3),
        },
        "by_confidence": [b for b in (bucket(0, .25), bucket(.25, .5), bucket(.5, .75), bucket(.75, 1.01)) if b],
        "d_histogram": {str(i): int((d == i).sum()) for i in range(0, int(d.max()) + 1)},
        "examples": examples,
    }

    print(f"\n\npositions analysed: {n:,}")
    o = out["overall"]
    print(f"disagreeing columns: mean {o['mean_disagreeing_columns']}   "
          f"two or more: {o['pct_positions_d_ge_2']}% of positions   one or none: {o['pct_positions_d_le_1']}%")
    print(f"coordination penalty: mean {o['mean_kl_nats']} nats, median {o['median_kl_nats']}")
    print(f"where the factorised confidence lands:  intended {o['mean_mass_intended']}   "
          f"other real words {o['mean_mass_other_real']}   non-words {o['mean_mass_non_words']}")
    print("\nby how confident the model was (top-1 probability):")
    print(f"  {'range':11s}{'share':>8s}{'mean KL':>10s}{'mean d':>8s}{'intended':>10s}{'other real':>12s}{'non-words':>11s}")
    for b in out["by_confidence"]:
        print(f"  {b['range']:11s}{b['share_pct']:>7.1f}%{b['mean_kl']:>10.3f}{b['mean_d']:>8.2f}"
              f"{b['mass_intended']:>10.3f}{b['mass_other_real']:>12.3f}{b['mass_non_words']:>11.3f}")

    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "step0_diversity.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"\nwrote results/step0_diversity.json")


if __name__ == "__main__":
    main()

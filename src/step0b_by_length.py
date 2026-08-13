"""
Step 0b — is the problem worse for short words or long ones?

The first measurement gave one average over all text. That hides something the
design might exploit: short words and long words behave differently, because
what matters is how many of the *accidental mixtures* happen to be real words.

For each word length we measure:
  share of text     how often a word of this length is the answer
  columns disagree  how many letter positions the live candidates differ in
  cost              the coordination penalty, in the usual units
  non-words         where the confidence lands
  real-mixture rate of everything the letter slots could spell, what fraction
                    are genuine words - this is the quantity that decides
                    whether refusing non-words helps

It also checks a specific idea: for three-letter words, is the middle letter
almost always a vowel? If short words are both the worst case and highly
constrained, a small lookup for them plus spelling for everything else may beat
either approach alone.
"""

from __future__ import annotations

import io
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import tiktoken
import torch

from gpt2 import GPT2
from step0_diversity import K_MAX, NUCLEUS, SEQ_LEN, analyse, build_symbols

sys.stdout.reconfigure(encoding="utf-8", errors="replace")   # step0_diversity already wrapped it
ROOT = Path(__file__).resolve().parent.parent
N_SEQ = 40
VOWELS = set(b"aeiouAEIOU")


def main():
    enc = tiktoken.get_encoding("gpt2")
    model = GPT2(ROOT / "models" / "gpt2.safetensors")
    pos_dim = 24
    sym, lens = build_symbols(enc, pos_dim)
    by_first = defaultdict(list)
    for i in range(enc.n_vocab):
        by_first[int(sym[i, 0])].append(i)
    by_first = {k: np.array(v) for k, v in by_first.items()}

    text = (ROOT / "data" / "tinystories-valid.txt").read_text(encoding="utf-8")[:700_000]
    text = text.replace("<|endoftext|>", "\n\n")
    ids = enc.encode(text)[: SEQ_LEN * N_SEQ]
    seqs = torch.tensor(ids[: (len(ids) // SEQ_LEN) * SEQ_LEN]).view(-1, SEQ_LEN)[:N_SEQ]
    print(f"{seqs.numel():,} positions of English\n")

    buckets = defaultdict(list)
    for s in range(seqs.shape[0]):
        p_all = torch.softmax(model.logits(seqs[s:s + 1])[0], -1).numpy()
        for t in range(SEQ_LEN - 1):
            p = p_all[t]
            order = np.argsort(-p)
            k = max(2, min(int(np.searchsorted(np.cumsum(p[order]), NUCLEUS) + 1), K_MAX))
            cand = order[:k]
            probs = p[cand] / p[cand].sum()
            r = analyse(probs, cand, sym, lens, by_first, pos_dim)
            true_len = int(lens[int(seqs[s, t + 1])])
            buckets[min(true_len, 11)].append(r)
        print(f"  sequence {s+1}/{seqs.shape[0]}", end="\r")

    total = sum(len(v) for v in buckets.values())
    rows = []
    print("\n\nby length of the word that was actually correct:\n")
    print(f"{'bytes':>6}{'share of text':>15}{'cols disagree':>15}{'cost':>9}"
          f"{'non-words':>11}{'real mixtures':>15}")
    for L in sorted(buckets):
        v = buckets[L]
        share = len(v) / total
        d = float(np.mean([x["d"] for x in v]))
        kl = float(np.mean([x["kl"] for x in v]))
        nw = float(np.mean([x["mass_on_non_words"] for x in v]))
        real = 1 - nw
        rows.append({"bytes": L, "n": len(v), "share_pct": round(100 * share, 2),
                     "mean_cols_disagree": round(d, 2), "mean_cost_nats": round(kl, 3),
                     "mass_non_words": round(nw, 3), "mass_real_words": round(real, 3)})
        lab = f"{L}" if L < 11 else "11+"
        print(f"{lab:>6}{share*100:>14.2f}%{d:>15.2f}{kl:>9.3f}{nw:>11.3f}{real:>15.3f}")

    # ---- the three-letter question, straight from the vocabulary ----
    three = [enc.decode_single_token_bytes(i) for i in range(enc.n_vocab)
             if int(lens[i]) == 3]
    three = [b for b in three if b and all(32 < c < 127 for c in b)]
    strip = [b.lstrip(b" ") for b in three]
    mid_vowel = sum(1 for b in strip if len(b) == 3 and b[1] in VOWELS)
    letters3 = [b for b in strip if len(b) == 3 and b.isalpha()]
    mid_vowel_alpha = sum(1 for b in letters3 if b[1] in VOWELS)

    # how much of the running text is covered by short words
    cnt = Counter(int(lens[i]) for i in ids)
    tot = sum(cnt.values())
    cover = {L: round(100 * sum(c for l, c in cnt.items() if l <= L) / tot, 1) for L in (2, 3, 4, 5, 6)}
    n_short = {L: int(sum(1 for i in range(enc.n_vocab) if 0 < int(lens[i]) <= L)) for L in (3, 4, 5)}

    out = {"positions": total, "by_length": rows,
           "three_letter": {
               "vocabulary_entries_3_bytes": len(three),
               "alphabetic_only": len(letters3),
               "middle_is_vowel_pct": round(100 * mid_vowel_alpha / max(len(letters3), 1), 1)},
           "text_covered_by_words_up_to_n_bytes_pct": cover,
           "vocabulary_entries_up_to_n_bytes": n_short}

    print("\nthe three-letter idea:")
    print(f"  three-letter entries in the vocabulary          {len(three):,}")
    print(f"  of the purely alphabetic ones ({len(letters3):,}), the middle letter is a vowel "
          f"{out['three_letter']['middle_is_vowel_pct']}% of the time")
    print("\nhow much running text is made of short words:")
    for L, c in cover.items():
        print(f"  words of {L} bytes or fewer cover {c}% of all text"
              + (f"   ({n_short[L]:,} such entries exist)" if L in n_short else ""))

    (ROOT / "results" / "step0b_by_length.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print("\nwrote results/step0b_by_length.json")


if __name__ == "__main__":
    main()

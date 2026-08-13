"""
Stage 1 — everything that can be established without training anything.

Four measurements:
  1  how much of the 32-position window the vocabulary actually uses
  2  can a clean code be read back exactly, without being told the word's length
  3  does that survive corruption, and how much
  4  what the nearest-match decoder does on day one, and whether its ranking
     carries any signal at all

numpy and tiktoken only. Runs in under a minute.
"""

from __future__ import annotations

import io
import json
import sys
from pathlib import Path

import numpy as np

from codec import CHAR_DIM, POS_DIM, KroneckerCodec, corrupt
from vocab import full_vocab

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
SIGMAS = [0.0, 0.05, 0.10, 0.20, 0.40, 0.80]
N_SAMPLE = 3000
RESULTS = Path(__file__).resolve().parent.parent / "results"


def m1_window_usage(tokens):
    occ = np.zeros((CHAR_DIM, POS_DIM), np.int64)
    lens = np.array([len(b) for b in tokens])
    for b in tokens:
        for p, bv in enumerate(b[:POS_DIM]):
            occ[bv, p] += 1
    used = int((occ > 0).sum())
    filled = int(occ.sum())
    reserved = len(tokens) * POS_DIM
    return {
        "vocab_entries": len(tokens),
        "mean_len_bytes": round(float(lens.mean()), 2),
        "median_len_bytes": int(np.median(lens)),
        "max_len_bytes": int(lens.max()),
        "longer_than_window": int((lens > POS_DIM).sum()),
        "longer_than_window_pct": round(float((lens > POS_DIM).mean() * 100), 3),
        "cells_used": used,
        "cells_total": CHAR_DIM * POS_DIM,
        "cells_never_used_pct": round((1 - used / (CHAR_DIM * POS_DIM)) * 100, 1),
        "slots_filled_pct": round(filled / reserved * 100, 2),
        "slots_empty_pct": round((1 - filled / reserved) * 100, 2),
        "per_position_coverage": [round(float(occ[:, p].sum() / len(tokens)), 4) for p in range(POS_DIM)],
    }


def m2_m3_readback(sample, codec, rng):
    """Clean readback, then readback from corrupted codes. Length is never given."""
    G = codec.encode_batch(list(sample))
    rows = []
    for s in SIGMAS:
        Gh = G if s == 0 else corrupt(G, s, rng)
        ok = sum(codec.decode(Gh[i]) == sample[i] for i in range(len(sample)))
        rows.append({"sigma": s, "exact": ok, "n": len(sample), "pct": round(ok / len(sample) * 100, 2)})
    return rows


def m3_margin(codec, word=b"mat", sigma=0.8, rng=None):
    """How much taller is the correct row than the tallest wrong one, in one column."""
    G = codec.encode_batch([word])
    Gh = corrupt(G, sigma, rng)[0]
    col = Gh[:, 0]
    right = float(col[word[0]])
    others = np.delete(col, word[0])
    return {"word": word.decode(), "sigma": sigma, "correct_row": round(right, 4),
            "tallest_wrong_row": round(float(others.max()), 4),
            "margin_x": round(right / max(others.max(), 1e-9), 1)}


def m4_day_one_search(sample, codec, rng, n_trials=3, n_ref=8000):
    """The nearest-match decoder, on a model that knows nothing.

    A random output is scored against every reference code by cosine similarity.
    The question is not only 'is it right' but 'does the ranking mean anything'.
    """
    ref = codec.flat(list(sample[:n_ref]))
    ref = ref / np.linalg.norm(ref, axis=1, keepdims=True)
    width = ref.shape[1]
    chance_sd = 1.0 / np.sqrt(width)
    trials = []
    for _ in range(n_trials):
        q = rng.normal(0, 1, width)
        q /= np.linalg.norm(q)
        sims = ref @ q
        order = np.argsort(-sims)
        trials.append({
            "best_word": sample[order[0]].decode("utf8", "replace"),
            "best_score": round(float(sims[order[0]]), 4),
            "rank10": round(float(sims[order[9]]), 4),
            "rank100": round(float(sims[order[99]]), 4),
            "rank1000": round(float(sims[order[999]]), 4),
            "spread_1_to_1000": round(float(sims[order[0]] - sims[order[999]]), 4),
            "best_in_sd": round(float(sims[order[0]]) / chance_sd, 2),
        })
    return {"n_reference_codes": len(ref), "code_width": width,
            "chance_sd": round(float(chance_sd), 4), "trials": trials}


def m4_trained_search(sample, codec, rng, sigma=0.03, n_ref=8000):
    """The same search once the model is nearly right — for contrast."""
    ref = codec.flat(list(sample[:n_ref]))
    refn = ref / np.linalg.norm(ref, axis=1, keepdims=True)
    i = 0
    q = corrupt(ref[i:i + 1].reshape(1, CHAR_DIM, POS_DIM), sigma, rng).reshape(-1)
    q /= np.linalg.norm(q)
    sims = refn @ q
    order = np.argsort(-sims)
    return {"target": sample[i].decode("utf8", "replace"), "sigma": sigma,
            "correct_score": round(float(sims[i]), 4),
            "runner_up": sample[order[1]].decode("utf8", "replace"),
            "runner_up_score": round(float(sims[order[1]]), 4),
            "correct_is_top1": bool(order[0] == i)}


def main():
    rng = np.random.default_rng(0)
    codec = KroneckerCodec(end_marker=True)
    tokens = list(full_vocab())
    fitting = [b for b in tokens if len(b) <= POS_DIM]
    sample = [fitting[i] for i in rng.choice(len(fitting), N_SAMPLE, replace=False)]

    out = {"vocabulary": "cl100k_base", "codec": {"char_dim": CHAR_DIM, "pos_dim": POS_DIM,
                                                  "end_marker": True, "code_width": codec.code_width}}
    out["m1_window_usage"] = m1_window_usage(tokens)
    out["m2_m3_readback"] = m2_m3_readback(sample, codec, rng)
    out["m3_margin"] = m3_margin(codec, rng=rng)
    out["m4_day_one_search"] = m4_day_one_search(sample, codec, rng)
    out["m4_trained_search"] = m4_trained_search(sample, codec, rng)

    u = out["m1_window_usage"]
    print(f"M1  {u['vocab_entries']:,} entries · mean {u['mean_len_bytes']} bytes · "
          f"{u['cells_never_used_pct']}% of cells never used · {u['slots_empty_pct']}% of slots empty · "
          f"{u['longer_than_window']} ({u['longer_than_window_pct']}%) too long")
    print("M2/M3 readback, length NOT given to the decoder:")
    for r in out["m2_m3_readback"]:
        print(f"      corruption {r['sigma']*100:>5.0f}%   {r['exact']}/{r['n']} exact   {r['pct']}%")
    m = out["m3_margin"]
    print(f"M3  one column of '{m['word']}' at {m['sigma']*100:.0f}% corruption: correct {m['correct_row']}, "
          f"tallest wrong {m['tallest_wrong_row']} -> {m['margin_x']}x margin")
    d = out["m4_day_one_search"]
    print(f"M4  nearest-match on day one ({d['n_reference_codes']:,} codes, chance sd {d['chance_sd']}):")
    for t in d["trials"]:
        print(f"      best '{t['best_word']}' {t['best_score']}  (= {t['best_in_sd']} sd)   "
              f"1000th {t['rank1000']}   spread {t['spread_1_to_1000']}")
    t = out["m4_trained_search"]
    print(f"    same search once trained ({t['sigma']*100:.0f}% error): '{t['target']}' scores "
          f"{t['correct_score']}, runner-up '{t['runner_up']}' {t['runner_up_score']}")

    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "stage1_codec.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"\nwrote {RESULTS/'stage1_codec.json'}")


if __name__ == "__main__":
    main()

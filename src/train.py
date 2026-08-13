"""
Stages 3 to 4 — train the arms and measure what they cost.

Arms
  lookup+head        ordinary embedding table, ordinary output head   (baseline)
  kron+head          Kronecker input path, ordinary output head       (isolates the head change)
  kron+parallel      Kronecker input, byte head, columns independent  (the paper's sketch)
  kron+sequential    Kronecker input, byte head, columns in order     (the fix)

Everything except the named piece is identical: same body, same data, same
optimiser, same seed. That is what makes the differences mean something.
"""

from __future__ import annotations

import argparse
import io
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

from codec import KroneckerCodec
from data import batches, build
from heads import (HybridHead, ParallelByteHead, SequentialByteHead, decode_split,
                   hybrid_symbol_table, symbol_table)
from model import Config, KroneckerInput, LookupInput, OrdinaryHead, TinyGPT

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
ROOT = Path(__file__).resolve().parent.parent


N_COMMON = 1024          # the commonest words, which the hybrid answers in one move

def make(arm, cfg, tokens, codec, pos_dim):
    inp = LookupInput(cfg) if arm.startswith("lookup") else KroneckerInput(cfg, list(tokens), codec)
    if arm.endswith("head"):
        head = OrdinaryHead(cfg)
    elif arm.endswith("parallel"):
        head = ParallelByteHead(cfg.d_model, pos_dim)
    elif arm.endswith("hybrid"):
        head = HybridHead(cfg.d_model, pos_dim, N_COMMON)
    else:
        head = SequentialByteHead(cfg.d_model, pos_dim)
    return TinyGPT(cfg, inp, head)


def tables_for(arm, tokens, pos_dim):
    """The hybrid needs different targets: common words are one symbol, not letters."""
    if arm.endswith("hybrid"):
        return hybrid_symbol_table(list(tokens), pos_dim, N_COMMON)
    return symbol_table(list(tokens), pos_dim)


def loss_of(model, x, y, vsym, vmsk):
    h = model.backbone(x)
    if isinstance(model.head, OrdinaryHead):
        return model.head.loss(h, y)
    N = h.shape[0] * h.shape[1]
    return model.head.loss(h.reshape(N, -1), vsym[y.reshape(-1)], vmsk[y.reshape(-1)])


@torch.no_grad()
def evaluate(model, val, cfg, vsym, vmsk, rng, n_batches=12, n_split=48):
    model.eval()
    gen = batches(val, 16, cfg.block_size, rng)
    tot, n = 0.0, 0
    for _ in range(n_batches):
        x, y = next(gen)
        tot += float(loss_of(model, x, y, vsym, vmsk)) * x.numel()
        n += x.numel()
    out = {"val_nats_per_token": tot / n}

    if not isinstance(model.head, OrdinaryHead):
        x, y = next(gen)
        h = model.backbone(x).reshape(-1, cfg.d_model)[:n_split]
        t = y.reshape(-1)[:n_split]
        logq = model.head.word_logprobs(h, vsym, vmsk)
        s = decode_split(logq, t)
        out.update({
            "raw_nats": float(s["raw_nats"].mean()),
            "restricted_nats": float(s["restricted_nats"].mean()),
            "recovered_by_regime_B_nats": float(s["recovered_nats"].mean()),
            "mass_on_real_words": float(s["mass_on_real_words"].mean()),
            "mass_on_non_words": float(s["mass_on_non_words"].mean()),
            "n_split_positions": int(len(t)),
        })
    model.train()
    return out


def run(arm, seed, steps, cfg, tokens, codec, pos_dim, train_ids, val_ids, log_every,
        ckpt_every=100, ckpt_dir=None):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    vsym, vmsk = tables_for(arm, tokens, pos_dim)
    model = make(arm, cfg, tokens, codec, pos_dim)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1e-3, total_steps=steps, pct_start=0.1)

    ck = (ckpt_dir / f"{arm.replace('+', '_')}_seed{seed}.pt") if ckpt_dir else None
    start, hist, spent = 1, [], 0.0

    # Mid-run checkpoints. Model, optimiser, schedule and both random-number
    # streams are saved together, so a resumed run continues along the same
    # path it would have taken rather than a merely similar one.
    if ck is not None and ck.exists():
        blob = torch.load(ck, map_location="cpu", weights_only=False)
        if blob.get("steps") == steps and blob.get("arm") == arm:
            model.load_state_dict(blob["model"])
            opt.load_state_dict(blob["opt"])
            sched.load_state_dict(blob["sched"])
            rng.bit_generator.state = blob["rng"]
            torch.set_rng_state(blob["torch_rng"])
            start, hist, spent = blob["step"] + 1, blob["history"], blob["elapsed"]
            print(f"    {arm:16s} seed {seed}  resuming from step {blob['step']}/{steps}"
                  f" ({spent/60:.1f} min already spent)")

    def save(step, elapsed):
        if ck is None:
            return
        torch.save({"arm": arm, "seed": seed, "steps": steps, "step": step,
                    "model": model.state_dict(), "opt": opt.state_dict(),
                    "sched": sched.state_dict(), "rng": rng.bit_generator.state,
                    "torch_rng": torch.get_rng_state(), "history": hist,
                    "elapsed": elapsed}, ck)

    gen = batches(train_ids, 32, cfg.block_size, rng)
    t0 = time.perf_counter()
    for i in range(start, steps + 1):
        x, y = next(gen)
        loss = loss_of(model, x, y, vsym, vmsk)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if i % log_every == 0 or i == start:
            hist.append({"step": i, "train_nats": round(loss.detach().item(), 4)})
            done = i - start + 1
            print(f"    {arm:16s} seed {seed}  step {i:>5}/{steps}  train {loss.detach().item():7.4f}"
                  f"  {(time.perf_counter()-t0)/done:.3f}s/step", end="\r")
        if i % ckpt_every == 0 and i < steps:
            save(i, spent + time.perf_counter() - t0)

    ev = evaluate(model, val_ids, cfg, vsym, vmsk, rng)
    mins = (spent + time.perf_counter() - t0) / 60
    print(f"    {arm:16s} seed {seed}  done in {mins:5.1f} min   "
          f"val {ev['val_nats_per_token']:7.4f}" +
          (f"   raw {ev['raw_nats']:.3f} -> regime B {ev['restricted_nats']:.3f}"
           f"   non-words {ev['mass_on_non_words']:.3f}" if "raw_nats" in ev else "") + "        ")
    if ck is not None and ck.exists():
        ck.unlink()                                    # finished; the run itself is now the record
    return {"arm": arm, "seed": seed, "minutes": round(mins, 2),
            "params": model.param_report(), "history": hist, **ev}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--arms", nargs="+",
                    default=["lookup+head", "kron+head", "kron+parallel", "kron+sequential", "kron+hybrid"])
    ap.add_argument("--out", default="stage3_train.json")
    ap.add_argument("--log-every", type=int, default=100)
    ap.add_argument("--ckpt-every", type=int, default=100,
                    help="save a mid-run checkpoint every N steps (about every 30-70 seconds)")
    a = ap.parse_args()

    tokens, train_ids, val_ids, info = build()
    pos_dim = max(len(t) for t in tokens) + 1
    cfg = Config(vocab_size=len(tokens))
    codec = KroneckerCodec(end_marker=True)
    print(f"corpus {info['train_tokens']:,} train / {info['val_tokens']:,} val tokens · "
          f"vocab {len(tokens)} · unknown {info['unknown_pct']}% · head columns {pos_dim}")
    print(f"{a.steps} steps x 32 x {cfg.block_size} = {a.steps*32*cfg.block_size:,} tokens per run\n")

    # Resume support: every completed run is written out immediately, and a
    # restart skips whatever is already on disk. Killing this at any point
    # costs at most the run currently in flight.
    (ROOT / "results").mkdir(exist_ok=True)
    out_path = ROOT / "results" / a.out
    blob = {"corpus": info, "config": cfg.__dict__, "steps": a.steps,
            "tokens_per_run": a.steps * 32 * cfg.block_size,
            "head_columns": pos_dim, "runs": []}
    if out_path.exists():
        prev = json.loads(out_path.read_text(encoding="utf-8"))
        if prev.get("steps") == a.steps:                 # only reuse comparable runs
            blob["runs"] = prev.get("runs", [])
            if blob["runs"]:
                done = ", ".join(f"{r['arm']}/{r['seed']}" for r in blob["runs"])
                print(f"resuming — already done: {done}\n")

    have = {(r["arm"], r["seed"]) for r in blob["runs"]}
    todo = [(arm, s) for arm in a.arms for s in a.seeds if (arm, s) not in have]
    if not todo:
        print("nothing left to do; every requested run is already in the results file")
        return
    print(f"{len(todo)} run(s) to go\n")

    ckpt_dir = ROOT / "checkpoints"
    ckpt_dir.mkdir(exist_ok=True)
    for arm, seed in todo:
        blob["runs"].append(run(arm, seed, a.steps, cfg, tokens, codec, pos_dim,
                                train_ids, val_ids, a.log_every, a.ckpt_every, ckpt_dir))
        out_path.write_text(json.dumps(blob, indent=1), encoding="utf-8")   # save now, not at the end

    print(f"\nwrote results/{a.out}")


if __name__ == "__main__":
    main()

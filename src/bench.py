"""
Stage 0 — replace the report's timing estimates with measurements.

Times a real forward and backward pass on this machine for each arm, and
reports the parameter split. No training, no data pipeline; just how fast the
thing actually runs here.
"""

from __future__ import annotations

import io
import json
import platform
import sys
import time
from pathlib import Path

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

import torch

from codec import KroneckerCodec
from model import ByteHead, Config, KroneckerInput, LookupInput, OrdinaryHead, TinyGPT, byte_targets_for
from vocab import toy_vocab


def time_arm(name, model, idx, targets, byte_t, byte_m, steps=12, warmup=3):
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4)
    bt = byte_t[targets] if byte_t is not None else None
    bm = byte_m[targets] if byte_m is not None else None
    for i in range(warmup + steps):
        if i == warmup:
            t0 = time.perf_counter()
        loss = model(idx, targets, byte_targets=bt, byte_mask=bm)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    dt = (time.perf_counter() - t0) / steps
    tok = idx.numel()
    return {
        "arm": name,
        "loss_at_init": round(loss.detach().item(), 3),
        "sec_per_step": round(dt, 4),
        "tokens_per_sec": int(tok / dt),
        "params": model.param_report(),
    }


def main():
    torch.manual_seed(0)
    cfg = Config()
    tokens = toy_vocab(cfg.vocab_size)
    codec = KroneckerCodec(char_dim=cfg.char_dim, pos_dim=cfg.pos_dim, end_marker=True)
    byte_t, byte_m = byte_targets_for(tokens, codec)

    B, T = 32, cfg.block_size
    idx = torch.randint(0, cfg.vocab_size, (B, T))
    targets = torch.randint(0, cfg.vocab_size, (B, T))

    arms = []
    arms.append(("lookup + ordinary head",
                 TinyGPT(cfg, LookupInput(cfg), OrdinaryHead(cfg))))
    arms.append(("kronecker + ordinary head",
                 TinyGPT(cfg, KroneckerInput(cfg, tokens, codec), OrdinaryHead(cfg))))
    arms.append(("kronecker + byte head",
                 TinyGPT(cfg, KroneckerInput(cfg, tokens, codec), ByteHead(cfg))))

    out = {
        "machine": {
            "platform": platform.platform(),
            "processor": platform.processor(),
            "torch": torch.__version__,
            "cuda": torch.cuda.is_available(),
            "threads": torch.get_num_threads(),
            "python": sys.version.split()[0],
        },
        "config": {"batch": B, **cfg.__dict__},
        "arms": [],
    }
    for name, m in arms:
        is_byte = isinstance(m.head, ByteHead)
        r = time_arm(name, m, idx, targets, byte_t if is_byte else None, byte_m if is_byte else None)
        out["arms"].append(r)
        p = r["params"]
        print(f"{name:28s} {r['sec_per_step']:.3f}s/step  {r['tokens_per_sec']:>7,} tok/s  "
              f"init loss {r['loss_at_init']:>7.3f}  "
              f"params in {p['input']:>9,} body {p['body']:>9,} head {p['head']:>9,}")

    # how long a 10-million-token run would take, per arm
    print()
    for r in out["arms"]:
        mins = 10_000_000 / r["tokens_per_sec"] / 60
        r["minutes_per_10M_tokens"] = round(mins, 1)
        print(f"{r['arm']:28s} 10M tokens ≈ {mins:5.1f} min   "
              f"3 seeds ≈ {3*mins/60:.1f} h")

    res = Path(__file__).resolve().parent.parent / "results"
    res.mkdir(exist_ok=True)
    (res / "stage0_timing.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"\nwrote {res / 'stage0_timing.json'}")


if __name__ == "__main__":
    main()

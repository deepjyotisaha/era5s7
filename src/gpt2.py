"""
GPT-2 small, loaded straight from the published safetensors file.

Written out rather than pulled in from a library, for two reasons: the machine
cannot reach the host that serves PyPI package files, and the tokenizer we
already have (tiktoken's "gpt2") is the same one GPT-2 shipped with. So the
only thing actually needed is the weights and about eighty lines of forward
pass.

This model is used only as a *source of realistic next-word distributions* for
the step 0 measurement. Nothing here is trained.
"""

from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F


def load_safetensors(path: str | Path) -> dict[str, torch.Tensor]:
    """Parse the format by hand: u64 header length, JSON header, raw tensor bytes."""
    DT = {"F32": (np.float32, 4), "F16": (np.float16, 2), "BF16": (np.uint16, 2)}
    raw = Path(path).read_bytes()
    (n,) = struct.unpack("<Q", raw[:8])
    header = json.loads(raw[8:8 + n])
    base = 8 + n
    out = {}
    for name, meta in header.items():
        if name == "__metadata__":
            continue
        dtype, _ = DT[meta["dtype"]]
        s, e = meta["data_offsets"]
        arr = np.frombuffer(raw[base + s:base + e], dtype=dtype).reshape(meta["shape"])
        out[name] = torch.from_numpy(arr.copy())
    return out


def gelu_new(x):
    """The tanh approximation GPT-2 actually used."""
    return 0.5 * x * (1.0 + torch.tanh(0.7978845608028654 * (x + 0.044715 * x ** 3)))


class GPT2:
    """Inference only. Weight names follow the published checkpoint."""

    def __init__(self, path: str | Path, n_layer=12, n_head=12, d_model=768):
        self.w = load_safetensors(path)
        self.n_layer, self.n_head, self.d_model = n_layer, n_head, d_model
        # some exports prefix everything with "transformer."
        if "wte.weight" not in self.w and "transformer.wte.weight" in self.w:
            self.w = {k.replace("transformer.", ""): v for k, v in self.w.items()}

    def _ln(self, x, p):
        return F.layer_norm(x, (x.shape[-1],), self.w[f"{p}.weight"], self.w[f"{p}.bias"], eps=1e-5)

    def _lin(self, x, p):
        """GPT-2 stores these as (in, out) — a plain matmul, not a transpose."""
        return x @ self.w[f"{p}.weight"] + self.w[f"{p}.bias"]

    @torch.no_grad()
    def logits(self, idx: torch.Tensor) -> torch.Tensor:
        """(B, T) token ids -> (B, T, vocab) scores."""
        B, T = idx.shape
        x = self.w["wte.weight"][idx] + self.w["wpe.weight"][:T]
        causal = torch.full((T, T), float("-inf")).triu(1)
        for i in range(self.n_layer):
            h = self._ln(x, f"h.{i}.ln_1")
            qkv = self._lin(h, f"h.{i}.attn.c_attn")
            q, k, v = qkv.split(self.d_model, dim=-1)
            hd = self.d_model // self.n_head
            q = q.view(B, T, self.n_head, hd).transpose(1, 2)
            k = k.view(B, T, self.n_head, hd).transpose(1, 2)
            v = v.view(B, T, self.n_head, hd).transpose(1, 2)
            att = (q @ k.transpose(-2, -1)) / (hd ** 0.5) + causal
            a = (att.softmax(-1) @ v).transpose(1, 2).reshape(B, T, self.d_model)
            x = x + self._lin(a, f"h.{i}.attn.c_proj")
            h = self._ln(x, f"h.{i}.ln_2")
            h = gelu_new(self._lin(h, f"h.{i}.mlp.c_fc"))
            x = x + self._lin(h, f"h.{i}.mlp.c_proj")
        x = self._ln(x, "ln_f")
        return x @ self.w["wte.weight"].T          # GPT-2 ties the head to the embedding

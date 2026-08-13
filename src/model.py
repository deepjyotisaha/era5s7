"""
A small transformer with a swappable front door and back door.

The body is fixed and ordinary. What varies is:

  input path   LookupInput      an ordinary embedding table          (baseline)
               KroneckerInput   fixed byte codec + one learned map   (the paper)

  output head  OrdinaryHead     one score per vocabulary word        (baseline)
               ByteHead         256 x 32 grid, read column by column (Problem 5)

Keeping the body identical is what makes the comparison mean anything.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from codec import CHAR_DIM, END_ROW, POS_DIM, KroneckerCodec


@dataclass
class Config:
    vocab_size: int = 4096
    block_size: int = 128
    n_layer: int = 4
    n_head: int = 4
    d_model: int = 128
    dropout: float = 0.0
    char_dim: int = CHAR_DIM
    pos_dim: int = POS_DIM


# --------------------------------------------------------------------- body

class Block(nn.Module):
    def __init__(self, c: Config):
        super().__init__()
        self.ln1 = nn.LayerNorm(c.d_model)
        self.attn = nn.MultiheadAttention(c.d_model, c.n_head, dropout=c.dropout, batch_first=True)
        self.ln2 = nn.LayerNorm(c.d_model)
        self.mlp = nn.Sequential(
            nn.Linear(c.d_model, 4 * c.d_model),
            nn.GELU(),
            nn.Linear(4 * c.d_model, c.d_model),
            nn.Dropout(c.dropout),
        )

    def forward(self, x, mask):
        h = self.ln1(x)
        a, _ = self.attn(h, h, h, attn_mask=mask, need_weights=False)
        x = x + a
        return x + self.mlp(self.ln2(x))


# -------------------------------------------------------------- input paths

class LookupInput(nn.Module):
    """The ordinary way: one learned row per word."""

    def __init__(self, c: Config):
        super().__init__()
        self.emb = nn.Embedding(c.vocab_size, c.d_model)

    def forward(self, idx):
        return self.emb(idx)

    def n_params(self):
        return sum(p.numel() for p in self.parameters())


class KroneckerInput(nn.Module):
    """The paper's way: a fixed grid per word, then one shared learned map.

    The codec table is a buffer, not a parameter — it is sized by the
    vocabulary but holds nothing trainable. The projection holds all the
    learned numbers and is not sized by the vocabulary at any point.
    """

    def __init__(self, c: Config, tokens: list[bytes], codec: KroneckerCodec):
        super().__init__()
        codes = codec.flat(tokens)                                  # (V, char*pos), fixed
        # persistent=False keeps this out of the saved state. It is 134 MB and
        # entirely determined by the vocabulary, so storing it in every
        # checkpoint would be 134 MB of writing to reproduce something we can
        # rebuild exactly in a second.
        self.register_buffer("codes", torch.from_numpy(codes).float(), persistent=False)
        self.proj = nn.Linear(codec.code_width, c.d_model, bias=False)

    def forward(self, idx):
        return self.proj(self.codes[idx])

    def n_params(self):
        return sum(p.numel() for p in self.parameters())


# --------------------------------------------------------------------- heads

class OrdinaryHead(nn.Module):
    """One score per vocabulary word. Grows with the vocabulary."""

    def __init__(self, c: Config):
        super().__init__()
        self.fc = nn.Linear(c.d_model, c.vocab_size, bias=False)

    def forward(self, x):
        return self.fc(x)

    def loss(self, x, targets, **_):
        logits = self.fc(x)
        return F.cross_entropy(logits.view(-1, logits.size(-1)), targets.reshape(-1))

    def n_params(self):
        return sum(p.numel() for p in self.parameters())


class ByteHead(nn.Module):
    """Spells the next word out: char_dim guesses in each of pos_dim columns.

    Does not grow with the vocabulary. Its output is laid out as the same
    256 x 32 grid the input codec produces, and read the same way.
    """

    def __init__(self, c: Config):
        super().__init__()
        self.char_dim, self.pos_dim = c.char_dim, c.pos_dim
        self.fc = nn.Linear(c.d_model, c.char_dim * c.pos_dim, bias=False)

    def forward(self, x):
        return self.fc(x).view(*x.shape[:-1], self.pos_dim, self.char_dim)

    def loss(self, x, targets, byte_targets=None, byte_mask=None):
        """Cross-entropy in every column, averaged per token.

        Columns after the end-of-word marker are masked out. That is not a
        convenience: the model defines a distribution over byte *strings* via
        the marker, so what happens past it carries no probability. It also
        stops the loss curve from being flattered by the model learning that
        most columns are empty padding.
        """
        logits = self.forward(x)                                    # (B,T,pos,char)
        logits = logits.reshape(-1, self.char_dim)
        tgt = byte_targets.reshape(-1)
        msk = byte_mask.reshape(-1)
        per = F.cross_entropy(logits[msk], tgt[msk], reduction="sum")
        n_tokens = byte_mask.any(dim=-1).sum().clamp(min=1)
        return per / n_tokens                                       # nats per token

    def n_params(self):
        return sum(p.numel() for p in self.parameters())


# -------------------------------------------------------------------- model

class TinyGPT(nn.Module):
    def __init__(self, c: Config, input_path: nn.Module, head: nn.Module):
        super().__init__()
        self.c = c
        self.inp = input_path
        self.pos = nn.Embedding(c.block_size, c.d_model)
        self.blocks = nn.ModuleList([Block(c) for _ in range(c.n_layer)])
        self.ln_f = nn.LayerNorm(c.d_model)
        self.head = head
        mask = torch.triu(torch.ones(c.block_size, c.block_size, dtype=torch.bool), diagonal=1)
        self.register_buffer("mask", mask)

    def backbone(self, idx):
        B, T = idx.shape
        x = self.inp(idx) + self.pos(torch.arange(T, device=idx.device))
        m = self.mask[:T, :T]
        for b in self.blocks:
            x = b(x, m)
        return self.ln_f(x)

    def forward(self, idx, targets=None, byte_targets=None, byte_mask=None):
        x = self.backbone(idx)
        if targets is None:
            return x
        return self.head.loss(x, targets, byte_targets=byte_targets, byte_mask=byte_mask)

    def param_report(self):
        body = sum(p.numel() for n, p in self.named_parameters()
                   if not n.startswith("inp.") and not n.startswith("head."))
        return {
            "input": self.inp.n_params(),
            "body": body,
            "head": self.head.n_params(),
            "total": sum(p.numel() for p in self.parameters()),
        }


# ------------------------------------------------------- byte-target helper

def byte_targets_for(tokens: list[bytes], codec: KroneckerCodec):
    """Per vocabulary entry: which row each column should pick, and where to stop.

    Returns (V, pos_dim) int64 targets and (V, pos_dim) bool mask. The mask is
    True for the word's bytes plus the one end-marker column after them.
    """
    V, P = len(tokens), codec.pos_dim
    tgt = np.zeros((V, P), dtype=np.int64)
    msk = np.zeros((V, P), dtype=bool)
    for i, b in enumerate(tokens):
        used = b[: P]
        for p, bv in enumerate(used):
            tgt[i, p] = bv
            msk[i, p] = True
        if len(used) < P:
            tgt[i, len(used)] = END_ROW
            msk[i, len(used)] = True
    return torch.from_numpy(tgt), torch.from_numpy(msk)

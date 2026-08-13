"""
The two byte heads, and the machinery for scoring them against real words.

ParallelByteHead    all columns answered at once, independently.
                    This is the design the paper sketches and step 0 measured
                    the cost of: it cannot express "cat or dog, nothing else".

SequentialByteHead  columns answered in order, each seeing the ones before it.
                    P(cat) = P(c) x P(a|c) x P(t|ca). That is the chain rule,
                    which is exact, so this head can represent any distribution
                    over strings. The price is that the letters are no longer
                    produced in one shot.

Symbols are 0..255 for byte values plus 256 for "the word ends here".
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

N_SYM = 257
END = 256


def symbol_table(tokens: list[bytes], pos_dim: int):
    """(V, pos_dim) symbols and (V, pos_dim) loss mask, END-padded."""
    V = len(tokens)
    sym = np.full((V, pos_dim), END, dtype=np.int64)
    msk = np.zeros((V, pos_dim), dtype=bool)
    for i, b in enumerate(tokens):
        b = b[: pos_dim - 1]
        for p, bv in enumerate(b):
            sym[i, p] = bv
            msk[i, p] = True
        sym[i, len(b)] = END
        msk[i, len(b)] = True          # the stop decision is part of the prediction
    return torch.from_numpy(sym), torch.from_numpy(msk)


class ParallelByteHead(nn.Module):
    def __init__(self, d_model: int, pos_dim: int):
        super().__init__()
        self.pos_dim = pos_dim
        self.fc = nn.Linear(d_model, pos_dim * N_SYM, bias=False)

    def column_logits(self, x):
        return self.fc(x).view(*x.shape[:-1], self.pos_dim, N_SYM)

    def loss(self, x, sym, msk):
        lg = self.column_logits(x).reshape(-1, N_SYM)
        t, m = sym.reshape(-1), msk.reshape(-1)
        tot = F.cross_entropy(lg[m], t[m], reduction="sum")
        return tot / msk.any(-1).sum().clamp(min=1)

    @torch.no_grad()
    def word_logprobs(self, x, vsym, vmsk):
        """(N, d) hidden states -> (N, V) log q(word), the factorised score."""
        lp = self.column_logits(x).log_softmax(-1)              # (N, pos, sym)
        # sum over each word's own symbols, up to and including its END column
        idx = vsym.T.unsqueeze(0).expand(lp.shape[0], -1, -1)   # (N, pos, V)
        picked = lp.gather(2, idx)                              # (N, pos, V)
        return (picked * vmsk.T.unsqueeze(0)).sum(1)

    def n_params(self):
        return sum(p.numel() for p in self.parameters())


class SequentialByteHead(nn.Module):
    """Same grid, but column p is answered knowing columns 1..p-1."""

    def __init__(self, d_model: int, pos_dim: int, emb: int = 64):
        super().__init__()
        self.pos_dim, self.d_model = pos_dim, d_model
        self.emb = nn.Embedding(N_SYM + 1, emb)                 # +1 for "no previous symbol"
        self.cell = nn.GRUCell(emb, d_model)
        self.out = nn.Linear(d_model, N_SYM, bias=False)
        self.bos = N_SYM

    def _run(self, h0, prev):
        """h0: (N, d). prev: (N, pos) symbols shifted right. -> (N, pos, sym)"""
        h = h0
        outs = []
        e = self.emb(prev)
        for p in range(self.pos_dim):
            h = self.cell(e[:, p], h)
            outs.append(self.out(h))
        return torch.stack(outs, 1)

    def _shift(self, sym):
        prev = torch.full_like(sym, self.bos)
        prev[:, 1:] = sym[:, :-1]
        return prev

    def loss(self, x, sym, msk):
        N = x.reshape(-1, self.d_model).shape[0]
        h0 = x.reshape(N, self.d_model)
        s, m = sym.reshape(N, self.pos_dim), msk.reshape(N, self.pos_dim)
        lg = self._run(h0, self._shift(s)).reshape(-1, N_SYM)
        t, mm = s.reshape(-1), m.reshape(-1)
        tot = F.cross_entropy(lg[mm], t[mm], reduction="sum")
        return tot / m.any(-1).sum().clamp(min=1)

    @torch.no_grad()
    def word_logprobs(self, x, vsym, vmsk):
        """(N, d) -> (N, V). Teacher-forces every vocabulary word in turn."""
        N, V, P = x.shape[0], vsym.shape[0], self.pos_dim
        prev = self._shift(vsym)                                 # (V, P)
        out = torch.empty(N, V)
        for i in range(N):                                       # N is small at eval time
            lg = self._run(x[i].expand(V, -1), prev).log_softmax(-1)
            picked = lg.gather(2, vsym.unsqueeze(-1)).squeeze(-1)
            out[i] = (picked * vmsk).sum(1)
        return out

    def n_params(self):
        return sum(p.numel() for p in self.parameters())


class HybridHead(nn.Module):
    """The in-order head, with the commonest whole words added to the first menu.

    Step 1 may answer with a whole common word — in which case the word is
    finished in one move and no letters are involved. Otherwise it answers with
    a letter and the machine spells the rest exactly as SequentialByteHead does.

    Every word therefore has exactly one route through the machine: common words
    are picked whole, everything else is spelled. Nothing is double-counted.
    """

    def __init__(self, d_model: int, pos_dim: int, n_common: int, emb: int = 64):
        super().__init__()
        self.pos_dim, self.d_model, self.n_common = pos_dim, d_model, n_common
        self.n_out = N_SYM + n_common
        self.emb = nn.Embedding(N_SYM + 1, emb)          # only letters are ever fed back
        self.cell = nn.GRUCell(emb, d_model)
        self.out = nn.Linear(d_model, self.n_out, bias=False)
        self.bos = N_SYM

    def _run(self, h0, prev):
        h, outs = h0, []
        e = self.emb(prev)
        for p in range(self.pos_dim):
            h = self.cell(e[:, p], h)
            lg = self.out(h)
            if p > 0:                                     # whole words are on the menu at step 1 only
                lg = lg.clone()
                lg[:, N_SYM:] = float("-inf")
            outs.append(lg)
        return torch.stack(outs, 1)

    def _shift(self, sym):
        prev = torch.full_like(sym, self.bos)
        prev[:, 1:] = sym[:, :-1].clamp(max=N_SYM - 1)    # word symbols are never fed back
        return prev

    def loss(self, x, sym, msk):
        N = x.reshape(-1, self.d_model).shape[0]
        h0 = x.reshape(N, self.d_model)
        s, m = sym.reshape(N, self.pos_dim), msk.reshape(N, self.pos_dim)
        lg = self._run(h0, self._shift(s)).reshape(-1, self.n_out)
        t, mm = s.reshape(-1), m.reshape(-1)
        tot = F.cross_entropy(lg[mm], t[mm], reduction="sum")
        return tot / m.any(-1).sum().clamp(min=1)

    @torch.no_grad()
    def word_logprobs(self, x, vsym, vmsk):
        N, V = x.shape[0], vsym.shape[0]
        prev = self._shift(vsym)
        out = torch.empty(N, V)
        for i in range(N):
            lg = self._run(x[i].expand(V, -1), prev).log_softmax(-1)
            picked = lg.gather(2, vsym.unsqueeze(-1)).squeeze(-1)
            out[i] = (picked * vmsk).sum(1)
        return out

    def n_params(self):
        return sum(p.numel() for p in self.parameters())


def hybrid_symbol_table(tokens: list[bytes], pos_dim: int, n_common: int):
    """Common words get a single whole-word symbol; everything else is spelled."""
    V = len(tokens)
    sym = np.full((V, pos_dim), END, dtype=np.int64)
    msk = np.zeros((V, pos_dim), dtype=bool)
    for i, b in enumerate(tokens):
        if 1 <= i <= n_common:                            # id 0 is the unknown token
            sym[i, 0] = N_SYM + (i - 1)
            msk[i, 0] = True
            continue
        b = b[: pos_dim - 1]
        for p, bv in enumerate(b):
            sym[i, p], msk[i, p] = bv, True
        sym[i, len(b)], msk[i, len(b)] = END, True
    return torch.from_numpy(sym), torch.from_numpy(msk)


@torch.no_grad()
def decode_split(logq, targets, tau=None):
    """Where the head's confidence lands, per position.

    logq: (N, V) log q(word) for every real word.
    Returns the three shares from Section 12.3, plus the two scores.

      mass on real words      = sum_v q(v)          (everything else is a non-word)
      raw score               = -log q(true word)   comparable to an ordinary model
      restricted score        = raw + log(mass)     regime B, after renormalising
    """
    q = logq.exp()
    mass_real = q.sum(1).clamp(max=1.0)
    raw = -logq[torch.arange(len(targets)), targets]
    restricted = raw + mass_real.log()
    return {
        "mass_on_real_words": mass_real,
        "mass_on_non_words": (1 - mass_real).clamp(min=0),
        "raw_nats": raw,
        "restricted_nats": restricted,
        "recovered_nats": raw - restricted,
    }

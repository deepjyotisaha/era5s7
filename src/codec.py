"""
The Kronecker byte codec, forwards and backwards.

Forwards (this ships in the paper): a token's UTF-8 bytes become a
char_dim x pos_dim grid with one mark per byte, at (byte value, position).

Backwards (this is Problem 5): a grid becomes a token again, by taking the
tallest value in each column. No vocabulary is consulted.

Everything here is fixed arithmetic. Nothing in this file is learned.
"""

from __future__ import annotations

import numpy as np

CHAR_DIM = 256          # one row per possible byte value
POS_DIM = 32            # one column per byte position
END_ROW = 0             # row 0 means "the word ends here"; UTF-8 text never contains byte 0


class KroneckerCodec:
    """Turns bytes into a grid and back again.

    Parameters
    ----------
    char_dim, pos_dim
        Grid shape. The published codec is 256 x 32.
    end_marker
        If True, reserve row 0 to mean "the word ends here" and mark it at the
        position just after the last byte. Without it a decoder has to be told
        how long the word is, which a real model does not know. Measured in
        the report, Section 5.3.
    znorm
        The paper's per-word rescaling. It is a monotone affine map applied to
        the whole code, so it cannot change which row is tallest in a column,
        and decoding is unaffected either way. Off by default so the marks sit
        at a readable 1/sqrt(L).
    """

    def __init__(self, char_dim=CHAR_DIM, pos_dim=POS_DIM, end_marker=True, znorm=False):
        self.char_dim = char_dim
        self.pos_dim = pos_dim
        self.end_marker = end_marker
        self.znorm = znorm

    # ---------------------------------------------------------------- forwards

    def encode(self, b: bytes) -> np.ndarray:
        """One token's bytes -> (char_dim, pos_dim) grid."""
        G = np.zeros((self.char_dim, self.pos_dim), dtype=np.float32)
        used = b[: self.pos_dim]                       # bytes past pos_dim are dropped
        n_marks = len(used) + (1 if self.end_marker and len(used) < self.pos_dim else 0)
        if n_marks == 0:
            return G
        h = 1.0 / np.sqrt(n_marks)
        for p, bv in enumerate(used):
            G[bv, p] = h
        if self.end_marker and len(used) < self.pos_dim:
            G[END_ROW, len(used)] = h
        if self.znorm:
            G = (G - G.mean()) / (G.std() + 1e-8)
        return G

    def encode_batch(self, tokens: list[bytes]) -> np.ndarray:
        """-> (n, char_dim, pos_dim)"""
        return np.stack([self.encode(b) for b in tokens])

    def flat(self, tokens: list[bytes]) -> np.ndarray:
        """-> (n, char_dim * pos_dim), the form the projection consumes."""
        return self.encode_batch(tokens).reshape(len(tokens), -1)

    # --------------------------------------------------------------- backwards

    def decode(self, G: np.ndarray) -> bytes:
        """One grid -> bytes. Tallest value in each column; stop at the marker.

        This is the whole reverse operation. There is no search, no comparison
        against a vocabulary, and no tuning.
        """
        G = G.reshape(self.char_dim, self.pos_dim)
        out = bytearray()
        for p in range(self.pos_dim):
            j = int(G[:, p].argmax())
            if self.end_marker and j == END_ROW:
                break
            out.append(j)
        return bytes(out)

    def decode_batch(self, G: np.ndarray) -> list[bytes]:
        G = G.reshape(-1, self.char_dim, self.pos_dim)
        return [self.decode(g) for g in G]

    # ------------------------------------------------------------ bookkeeping

    @property
    def code_width(self) -> int:
        return self.char_dim * self.pos_dim

    def truncates(self, b: bytes) -> bool:
        """True if this token is longer than the window and loses bytes."""
        return len(b) > self.pos_dim

    def projection_params(self, d_model: int) -> int:
        """Learned numbers in the input projection. Note the absence of |V|."""
        return self.code_width * d_model


def corrupt(codes: np.ndarray, sigma: float, rng: np.random.Generator) -> np.ndarray:
    """Add noise worth `sigma` times each code's own size.

    Scaling by each code's norm and by sqrt(width) is what makes the comparison
    fair across codes of different widths: a 512-number code and an 8,192-number
    code then face the same *percentage* of error rather than the same raw
    amount. Adding the same absolute jitter to both would quietly punish
    whichever code has more numbers, and produce a convincing wrong answer.
    """
    flat = codes.reshape(len(codes), -1)
    size = np.linalg.norm(flat, axis=1, keepdims=True)
    jitter = rng.normal(0.0, 1.0, flat.shape) * (sigma * size / np.sqrt(flat.shape[1]))
    return (flat + jitter).reshape(codes.shape)

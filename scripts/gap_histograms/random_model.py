"""The random model of item 4, as a set of "elements" for gaps.window_tables.

Level y >= 1, q = prod_{p <= y} p and rho = prod_{p <= y} (1 - 1/p). For each
prime p <= y a residue class c_p mod p is chosen uniformly at random,
independently, and every integer in it is struck out. Each surviving n >= n0
(n0 the least integer >= 3 with rho log n0 >= 1) is then a model prime with
probability 1 / (rho log n), independently. Level 1 sieves nothing (Cramer's
model, rho = 1).

Every random choice is a function of (seed, n) alone, so a range gives the same
model primes however it is cut into segments, which window_tables relies on
(the window, the tail past it and the partial gaps are generated separately):

- the classes c_p come from numpy's PCG64 seeded by SeedSequence(entropy=(BASE, y, seed));
- the coin for n is the uniform u_n = U_j[n - j B] (B = 2**20, j = n // B), where
  U_j = Generator(Philox(key=K, counter=(0, j, 0, 0))).random(B) and K is two
  64-bit words from SeedSequence(entropy=(BASE, y, seed, 1)); n is a model prime
  when it survives, n >= n0 and u_n < 1 / (rho log n), with log in double
  precision (numpy.log).
"""

from __future__ import annotations

import math
from collections.abc import Iterator
from dataclasses import dataclass, field

import numpy as np

BASE = 20261221  # the request's date; recorded in the manifest
BLOCK = 1 << 20


def primes_upto(y: int) -> list[int]:
    """Return the primes <= y (small y)."""
    return [p for p in range(2, y + 1) if all(p % d for d in range(2, math.isqrt(p) + 1))]


@dataclass(frozen=True)
class RandomModel:
    """One realization of the model: level y, seed."""

    y: int
    seed: int
    kind: str = "model"
    classes: tuple[tuple[int, int], ...] = field(init=False)
    key: tuple[int, int] = field(init=False)
    rho: float = field(init=False)
    n0: int = field(init=False)

    def __post_init__(self) -> None:
        """Draw the struck classes; derive the coin key, rho and n0."""
        ps = primes_upto(self.y) if self.y >= 2 else []
        rng = np.random.Generator(
            np.random.PCG64(np.random.SeedSequence((BASE, self.y, self.seed)))
        )
        classes = tuple((p, int(rng.integers(p))) for p in ps)
        key = np.random.SeedSequence((BASE, self.y, self.seed, 1)).generate_state(2, np.uint64)
        rho = math.prod(1 - 1 / p for p in ps)
        n0 = 3
        while rho * math.log(n0) < 1:
            n0 += 1
        object.__setattr__(self, "classes", classes)
        object.__setattr__(self, "key", (int(key[0]), int(key[1])))
        object.__setattr__(self, "rho", rho)
        object.__setattr__(self, "n0", n0)

    def _uniforms(self, j: int) -> np.ndarray:
        bitgen = np.random.Philox(key=np.array(self.key, dtype=np.uint64), counter=[0, j, 0, 0])
        return np.random.Generator(bitgen).random(BLOCK)

    def _block(self, j: int, lo: int, hi: int) -> np.ndarray:
        """Model primes in [lo, hi), inside block j."""
        start = j * BLOCK
        L = hi - lo
        alive = np.ones(L, dtype=bool)
        for p, c in self.classes:
            alive[(c - lo) % p :: p] = False
        n = lo + np.flatnonzero(alive).astype(np.int64)
        n = n[n >= self.n0]
        u = self._uniforms(j)[n - start]
        # every threshold in the block is at most the one at its first integer, so
        # only the u below that bound (with a margin far beyond rounding) can be heads
        first = max(lo, self.n0)
        cap = (1.0 + 1e-9) / (self.rho * math.log(first)) if first > 1 else 2.0
        cand = u < cap
        n, u = n[cand], u[cand]
        heads = u < 1.0 / (self.rho * np.log(n.astype(np.float64)))
        return n[heads]

    def segments(self, lo: int, hi: int, seg_odds: int = 0) -> Iterator[np.ndarray]:
        """Yield the model primes in [lo, hi), block by block (seg_odds is ignored)."""
        lo = max(lo, 1)
        while lo < hi:
            j = lo // BLOCK
            top = min(hi, (j + 1) * BLOCK)
            yield self._block(j, lo, top)
            lo = top

    def between(self, lo: int, hi: int, seg_odds: int = 0) -> np.ndarray:
        """All the model primes in [lo, hi)."""
        parts = list(self.segments(lo, hi))
        return np.concatenate(parts) if parts else np.zeros(0, dtype=np.int64)

    def describe(self) -> dict:
        """Return what the manifest records about this realization."""
        return {
            "y": self.y,
            "seed": self.seed,
            "seed_sequence_classes": [BASE, self.y, self.seed],
            "seed_sequence_coins": [BASE, self.y, self.seed, 1],
            "philox_key": list(self.key),
            "block": BLOCK,
            "classes": [list(c) for c in self.classes],
            "rho": self.rho,
            "n0": self.n0,
        }

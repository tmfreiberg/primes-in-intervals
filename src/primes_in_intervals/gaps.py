"""Exact joint gap histograms of the primes, and of the integers coprime to a primorial.

For a sorted set of integers ``p_1 < p_2 < ...`` (the primes, or the integers
coprime to ``q = prod_{p <= y} p``) write ``g_k = p_{k+1} - p_k`` and
``d_{k,r} = p_{k+r} - p_k``.  For a window ``(a, b]`` this module counts,
exactly and in one pass over the elements:

- ``C_r(g, d)``: the joint histogram of ``(g_k, d_{k,r})`` over the ``k`` with
  ``p_k`` in the window, for ``d <= Dmax`` (``Cin``), with one overflow bin per
  ``g`` for ``d > Dmax`` (``Cover``);
- the tallies from which the exact tables ``Z(H, m)`` (integers ``n`` in the
  window with ``m`` elements in ``(n, n + H]``) and ``P(H, m)`` (the same, over
  the elements ``n``) follow for every ``H <= Hmax``;
- for the primes, the histogram of ``floor(1000 d_{k,r} / log p_k)`` and the
  tallies for ``#{p_k : pi(p_k + kappa log p_k) - pi(p_k) = m}`` at
  ``kappa = j / kden``.

``Z`` is not taken from ``C_r``: for ``n`` in ``[p_k, p_{k+1})`` the number of
``n`` with at least ``r`` elements in ``(n, n + H]`` is
``max(0, min(g_k, H - e))`` with ``e = p_{k+r} - p_{k+1} = d_{k,r} - g_k``, which
is positive for some ``d_{k,r} > Dmax`` when ``g_k`` is large.  So ``Z`` comes
from its own exact table of ``(min(g_k, Hmax), e)`` over ``e < Hmax``.

The work is additive over windows: the tables of ``(a, c]`` and ``(c, b]`` add
up to those of ``(a, b]``, which is how long windows are split across
processes.  Nothing here is approximate; the only floating-point steps are the
``log p_k`` of the third item, and the number of ``kappa`` comparisons that
fall within rounding of a tie is counted (``kappa_close``).
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np

__all__ = [
    "Params",
    "Elements",
    "Tables",
    "window_tables",
    "z_table",
    "p_table",
    "kappa_table",
]

#: Stands for "no element within reach": larger than any ``d`` that is counted.
SENTINEL = np.int64(1) << np.int64(60)

#: Odd primes struck by a periodic pattern rather than one at a time.
_PATTERN_PRIMES = (3, 5, 7, 11, 13)


@dataclass(frozen=True)
class Params:
    """Sizes of the tables, and of the work units.

    Attributes
    ----------
    R : int
        ``C_r`` and the log-normalized histogram are kept for ``r = 1 .. R``.
    Dmax : int
        ``C_r(g, d)`` is exact for ``d <= Dmax``; larger ``d`` go to one bin.
    Hmax : int
        ``Z(H, m)`` and ``P(H, m)`` are available for ``H = 1 .. Hmax``.
    gmax : int
        Bound on every gap counted (``g < gmax``), checked as it runs.
    kden, kjmax : int
        ``kappa = j / kden`` for ``j = 1 .. kjmax``.
    logscale, logmax : int
        Bins ``floor(logscale * d / log p)`` for ``0 .. logmax - 1``, and one
        overflow bin for ``>= logmax``.
    rcap : int
        Largest ``r`` ever looked at; reaching it without exhausting the
        counts is an error, not a truncation.
    tail : int
        How far past the window the elements are generated, so that each
        ``p_{k+r}`` that matters is the true one.
    seg_odds : int
        Odd integers per sieve segment.
    """

    R: int = 30
    Dmax: int = 400
    Hmax: int = 300
    gmax: int = 2048
    kden: int = 20
    kjmax: int = 120
    logscale: int = 1000
    logmax: int = 12000
    rcap: int = 256
    tail: int = 4096
    seg_odds: int = 1 << 25

    def __post_init__(self) -> None:
        """Check that the sizes are consistent with one another."""
        if not (1 <= self.R <= self.rcap and 1 <= self.Hmax):
            raise ValueError("need 1 <= R <= rcap and Hmax >= 1")
        if self.tail < self.gmax + max(self.Dmax, self.Hmax) + 1:
            raise ValueError("tail must exceed gmax + max(Dmax, Hmax)")


# ---------------------------------------------------------------------------
# Elements: the primes, or the integers coprime to a primorial
# ---------------------------------------------------------------------------


def _odd_primes_upto(n: int) -> np.ndarray:
    """Odd primes ``<= n``, by a plain odd-only sieve (int64, ascending)."""
    if n < 3:
        return np.zeros(0, dtype=np.int64)
    size = (n - 1) // 2  # index i stands for 2 i + 1, i = 1 .. size
    s = np.ones(size + 1, dtype=bool)
    s[0] = False
    for i in range(1, (math.isqrt(n) - 1) // 2 + 1):
        if s[i]:
            p = 2 * i + 1
            s[(p * p - 1) // 2 :: p] = False
    return (2 * np.flatnonzero(s) + 1).astype(np.int64)


_base_cache: dict[str, np.ndarray] = {"primes": np.zeros(0, dtype=np.int64)}
_base_limit = [0]


def _base_primes(limit: int) -> np.ndarray:
    """Odd primes ``<= limit``, cached and extended as larger limits are asked for."""
    if limit > _base_limit[0]:
        new = max(limit, 2 * _base_limit[0])
        _base_cache["primes"] = _odd_primes_upto(new)
        _base_limit[0] = new
    ps = _base_cache["primes"]
    return ps[: int(np.searchsorted(ps, limit, side="right"))]


@lru_cache(maxsize=8)
def _pattern(ps: tuple[int, ...]) -> np.ndarray:
    """Over odd ``n = 2 j + 1``, ``j = 0 .. W - 1`` (``W = prod ps``): ``n`` prime to every p."""
    W = math.prod(ps)
    n = 2 * np.arange(W, dtype=np.int64) + 1
    ok = np.ones(W, dtype=bool)
    for p in ps:
        ok &= n % p != 0
    return ok


def _strike(lo_o: int, L: int, strike: np.ndarray, from_square: bool) -> np.ndarray:
    """Survivors among the ``L`` odd integers ``lo_o, lo_o + 2, ...`` (``lo_o`` odd).

    Every odd multiple of each ``p`` in ``strike`` is struck: from ``p * p`` on
    when ``from_square`` (a sieve for primes), otherwise from ``p`` itself (for
    the integers coprime to the product).
    """
    small = tuple(p for p in _PATTERN_PRIMES if p in set(strike[:8].tolist()))
    if small:
        W = math.prod(small)
        j0 = ((lo_o - 1) // 2) % W
        seg = np.tile(np.roll(_pattern(small), -j0), L // W + 2)[:L].copy()
        if from_square:  # the pattern struck the small primes themselves
            for p in small:
                if lo_o <= p < lo_o + 2 * L:
                    seg[(p - lo_o) // 2] = True
    else:
        seg = np.ones(L, dtype=bool)
    rest = strike[strike > _PATTERN_PRIMES[-1]] if small else strike
    if rest.size:
        c = -(-lo_o // rest)
        c += c % 2 == 0  # odd multiples only
        m = c * rest
        if from_square:
            m = np.maximum(m, rest * rest)
        idx = (m - lo_o) // 2
        keep = idx < L
        for i, p in zip(idx[keep].tolist(), rest[keep].tolist(), strict=True):
            seg[i::p] = False
    return seg


@dataclass(frozen=True)
class Elements:
    """The set being counted: ``kind`` is ``"primes"`` or ``"coprime"`` (to the primes <= y)."""

    kind: str = "primes"
    y: int = 0

    def __post_init__(self) -> None:
        """Check the kind, and that a primorial has ``y >= 2``."""
        if self.kind not in ("primes", "coprime"):
            raise ValueError(f"unknown kind {self.kind!r}")
        if self.kind == "coprime" and self.y < 2:
            raise ValueError("coprime needs y >= 2 (the elements are then all odd)")

    @property
    def modulus(self) -> int:
        """``q = prod_{p <= y} p`` for ``"coprime"``; 0 for the primes."""
        if self.kind != "coprime":
            return 0
        return 2 * math.prod(_base_primes(self.y).tolist())

    def segments(self, lo: int, hi: int, seg_odds: int) -> Iterator[np.ndarray]:
        """Yield the elements in ``[lo, hi)``, ascending, as int64 arrays segment by segment."""
        lo = max(lo, 1)
        if hi <= lo:
            return
        if self.kind == "primes" and lo <= 2 < hi:
            yield np.array([2], dtype=np.int64)
        if self.kind == "primes":
            strike = _base_primes(math.isqrt(hi - 1))
        else:
            strike = _base_primes(self.y)
        start = lo if lo % 2 else lo + 1
        while start < hi:
            L = min(seg_odds, (hi - start + 1) // 2)
            seg = _strike(start, L, strike, from_square=self.kind == "primes")
            if self.kind == "primes" and start == 1:
                seg[0] = False  # 1 is not prime
            yield start + 2 * np.flatnonzero(seg).astype(np.int64)
            start += 2 * L

    def between(self, lo: int, hi: int, seg_odds: int = 1 << 25) -> np.ndarray:
        """All the elements in ``[lo, hi)`` as one array."""
        parts = list(self.segments(lo, hi, seg_odds))
        return np.concatenate(parts) if parts else np.zeros(0, dtype=np.int64)


# ---------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------


@dataclass
class Tables:
    """Exact tallies for one window ``(a, b]``; windows that tile add up."""

    params: Params
    with_log: bool
    a: int
    b: int
    n_elements: int = 0
    z_interior_n: int = 0
    kappa_close: int = 0
    Cin: np.ndarray = field(init=False)
    Cover: np.ndarray = field(init=False)
    Lh: np.ndarray = field(init=False)
    Pt: list[np.ndarray] = field(default_factory=list)
    Zt: list[np.ndarray] = field(default_factory=list)
    Kt: list[np.ndarray] = field(default_factory=list)
    Zb: np.ndarray = field(init=False)

    def __post_init__(self) -> None:
        """Allocate the fixed-size tables."""
        p = self.params
        self.Cin = np.zeros((p.R + 1, p.Dmax + 1, p.Dmax + 1), dtype=np.int64)
        self.Cover = np.zeros((p.R + 1, p.gmax), dtype=np.int64)
        self.Lh = np.zeros((p.R + 1, p.logmax + 1), dtype=np.int64)
        self.Zb = np.zeros((p.Hmax + 1, p.rcap + 2), dtype=np.int64)

    def _row(self, rows: list[np.ndarray], r: int, size: int) -> np.ndarray:
        while len(rows) < r:
            rows.append(np.zeros(size, dtype=np.int64))
        return rows[r - 1]

    def __add__(self, other: Tables) -> Tables:
        """Tallies of two adjacent windows ``(a, c]`` and ``(c, b]`` combined."""
        if other.params != self.params or other.with_log != self.with_log:
            raise ValueError("tables built with different parameters")
        if self.b != other.a:
            raise ValueError(f"windows do not tile: ({self.a}, {self.b}] + ({other.a}, {other.b}]")
        out = Tables(self.params, self.with_log, self.a, other.b)
        out.n_elements = self.n_elements + other.n_elements
        out.z_interior_n = self.z_interior_n + other.z_interior_n
        out.kappa_close = self.kappa_close + other.kappa_close
        out.Cin = self.Cin + other.Cin
        out.Cover = self.Cover + other.Cover
        out.Lh = self.Lh + other.Lh
        out.Zb = self.Zb + other.Zb
        for name in ("Pt", "Zt", "Kt"):
            x, y = getattr(self, name), getattr(other, name)
            n = max(len(x), len(y))
            rows = []
            for i in range(n):
                if i < len(x) and i < len(y):
                    rows.append(x[i] + y[i])
                else:
                    rows.append((x[i] if i < len(x) else y[i]).copy())
            setattr(out, name, rows)
        return out

    @property
    def rmax(self) -> int:
        """Largest ``r`` with any count in ``P`` or ``Z`` (``m`` never exceeds it)."""
        r = 0
        for rows in (self.Pt, self.Zt, self.Kt):
            for i, row in enumerate(rows, start=1):
                if row.any():
                    r = max(r, i)
        nz = np.flatnonzero(self.Zb.any(axis=0))
        return max(r, int(nz[-1]) if nz.size else 0)


def _process_numpy(T: Tables, P: np.ndarray, n: int) -> None:
    """Add the elements ``P[0 .. n-1]`` of ``(T.a, T.b]`` to ``T``.

    ``P`` continues with the next ``rcap + 1`` elements (or the sentinel).
    """
    pr = T.params
    p = P[:n]
    nxt = P[1 : n + 1]
    g = nxt - p
    if g.size and int(g.max()) >= pr.gmax:
        raise RuntimeError(f"gap {int(g.max())} >= gmax = {pr.gmax}")
    T.n_elements += n
    zin = nxt <= T.b + 1  # gaps lying wholly in the window (for Z)
    T.z_interior_n += int(g[zin].sum())
    H, D1, R = pr.Hmax, pr.Dmax + 1, pr.R
    ghist = np.bincount(g, minlength=pr.gmax)
    # Each count at r involves only the k with d_{k,r} <= bound_k:
    #   r <= R: C_r needs d <= Dmax, the log histogram floor(logscale d / log p) < logmax;
    #   every r: Z needs e = d - g < H, i.e. d <= H - 1 + g, which also covers P (d <= H)
    #   and kappa ((kden d) / log p <= kjmax + 1, checked in window_tables).
    # d_{k,r} grows with r, so an element past its bound stays past it and is dropped;
    # the overflow bins (d > Dmax, and >= logmax) come from the totals by subtraction.
    late = H - 1 + g
    if T.with_log:
        logp = np.log(p.astype(np.float64))
        # past these, floor(logscale d / log p) >= logmax, and (kden d) / log p > kjmax + 1
        lbound = np.floor(pr.logmax * logp / pr.logscale).astype(np.int64) + 1
        kbound = np.floor((pr.kjmax + 1) * logp / pr.kden).astype(np.int64) + 1
        early = np.maximum(np.maximum(late, pr.Dmax), lbound)
    else:
        lbound = kbound = np.zeros(n, dtype=np.int64)
        early = np.maximum(late, pr.Dmax)
    ks = np.arange(n, dtype=np.int64)
    ps, gs, zs, bs, ls = p, g, zin, early, late
    gzs = np.minimum(g, H)
    lps = logp if T.with_log else p
    lbs, kbs = lbound, kbound
    full = True  # ks is still 0 .. n - 1, so P can be sliced instead of gathered
    for r in range(1, pr.rcap + 1):
        if r == R + 1:
            bs = ls
        d = P[r : r + n] - ps if full else P[ks + r] - ps
        keep = d <= bs
        nk = int(np.count_nonzero(keep))
        if nk < 0.85 * d.size:  # extra elements are harmless (masked below); drop them in bulk
            ks, ps, gs, zs, bs, ls, gzs, lps, lbs, kbs, d = (
                x[keep] for x in (ks, ps, gs, zs, bs, ls, gzs, lps, lbs, kbs, d)
            )
            full = False
        if r <= R:
            inb = d <= pr.Dmax
            gi = gs[inb]
            T.Cin[r] += np.bincount(gi * D1 + d[inb], minlength=D1 * D1).reshape(D1, D1)
            T.Cover[r] += ghist - np.bincount(gi, minlength=pr.gmax)
            if T.with_log:
                near = d <= lbs
                f = np.floor((pr.logscale * d[near].astype(np.float64)) / lps[near])
                inside = f < pr.logmax
                T.Lh[r, : pr.logmax] += np.bincount(f[inside].astype(np.int64), minlength=pr.logmax)
                T.Lh[r, pr.logmax] += n - int(np.count_nonzero(inside))
        e = d - gs
        live = e < H
        if not live.any():
            if r > R:
                return
            continue
        T._row(T.Pt, r, H + 1)[:] += np.bincount(d[d <= H], minlength=H + 1)
        ze = zs & live
        T._row(T.Zt, r, (H + 1) * H)[:] += np.bincount(gzs[ze] * H + e[ze], minlength=(H + 1) * H)
        if T.with_log:
            near = d <= kbs
            if not near.any():
                continue
            u = (pr.kden * d[near].astype(np.float64)) / lps[near]  # d <= (j/kden) log p iff j >= u
            uu = u[u <= pr.kjmax + 1]
            jmin = np.ceil(uu).astype(np.int64)
            # comparisons within rounding of a tie (a few ulp of u): reported, not resolved
            T.kappa_close += int(np.count_nonzero(np.abs(uu - np.rint(uu)) <= 1e-12 * uu))
            T._row(T.Kt, r, pr.kjmax + 2)[:] += np.bincount(jmin, minlength=pr.kjmax + 2)
    raise RuntimeError(f"rcap = {pr.rcap} reached with counts still nonzero")


def _direct_z(T: Tables, elements: Elements, lo: int, hi: int) -> None:
    """Count ``Z`` directly for the integers ``n`` in ``[lo, hi)`` (the partial gaps)."""
    if hi <= lo:
        return
    H = T.params.Hmax
    Q = elements.between(lo + 1, hi + H)
    n = np.arange(lo, hi, dtype=np.int64)
    base = np.searchsorted(Q, n, side="right")
    Hs = np.arange(1, H + 1, dtype=np.int64)
    X = np.searchsorted(Q, n[:, None] + Hs[None, :], side="right") - base[:, None]
    if int(X.max()) >= T.Zb.shape[1]:
        raise RuntimeError("a partial gap has more elements within Hmax than rcap allows")
    for h in range(1, H + 1):
        T.Zb[h] += np.bincount(X[:, h - 1], minlength=T.Zb.shape[1])[: T.Zb.shape[1]]


def window_tables(
    a: int,
    b: int,
    elements: Elements,
    params: Params | None = None,
    engine: str = "numpy",
) -> Tables:
    """Exact tables for the elements ``p_k`` and integers ``n`` in ``(a, b]``.

    Parameters
    ----------
    a, b : int
        The window ``(a, b]``, ``0 <= a <= b``.
    elements : Elements
        Primes, or integers coprime to a primorial.
    params : Params, optional
        Table sizes; the defaults are those of the request.
    engine : {"numpy", "numba"}
        ``"numpy"`` is the reference; ``"numba"`` (the ``research`` extra) gives
        the same tables many times faster.

    Returns
    -------
    Tables
    """
    pr = params or Params()
    if not 0 <= a <= b:
        raise ValueError("need 0 <= a <= b")
    with_log = elements.kind == "primes"
    T = Tables(pr, with_log, a, b)
    if with_log and (pr.kjmax + 1) / pr.kden * math.log(b + pr.tail + 2) >= pr.Hmax:
        raise ValueError("kappa range reaches past Hmax; raise Hmax")
    _process: Callable[[Tables, np.ndarray, int], None]
    if engine == "numba":
        from primes_in_intervals.gaps_fast import Kernel

        kernel = Kernel(T)
        _process = kernel
    elif engine == "numpy":
        _process = _process_numpy
    else:
        raise ValueError(f"unknown engine {engine!r}")
    hi = b + 1 + pr.tail
    buf = np.zeros(0, dtype=np.int64)
    first = None
    for seg in elements.segments(a + 1, hi, pr.seg_odds):
        if first is None and seg.size:
            first = int(seg[0])
        buf = np.concatenate([buf, seg]) if buf.size else seg
        n_own = int(np.searchsorted(buf, b, side="right"))
        # keep the last element of the window back for the final step, which
        # needs it (and its successor) for the partial gap at b
        n = min(n_own - 1, buf.size - (pr.rcap + 1))
        if n > 0:
            _process(T, buf, n)
            buf = buf[n:]
    n_own = int(np.searchsorted(buf, b, side="right"))
    padded = np.concatenate([buf, np.full(pr.rcap + 1, SENTINEL, dtype=np.int64)])
    if n_own > 0:
        _process(T, padded, n_own)
    if engine == "numba":
        kernel.finish(T)
    # Partial gaps, counted directly: from a + 1 to the first element, and from
    # the last element of the window to b when its gap runs past b.
    p_first = first if first is not None else hi
    _direct_z(T, elements, a + 1, min(p_first, b + 1))
    if n_own > 0 and int(padded[n_own]) > b + 1:
        _direct_z(T, elements, int(buf[n_own - 1]), b + 1)
    return T


# ---------------------------------------------------------------------------
# Final tables
# ---------------------------------------------------------------------------


def _ge_to_dist(Nge: np.ndarray) -> np.ndarray:
    """``Nge[m, x] = #{X >= m}`` (rows m = 0 .. M, last row 0) to ``#{X = m}``."""
    return Nge[:-1] - Nge[1:]


def z_table(T: Tables) -> np.ndarray:
    """``Z[H, m]`` for ``H = 0 .. Hmax`` (row 0 unused) and ``m = 0 .. rmax``."""
    H = T.params.Hmax
    M = T.rmax
    Nge = np.zeros((M + 2, H + 1), dtype=np.int64)
    Nge[0, :] = T.z_interior_n
    for r, flat in enumerate(T.Zt[:M], start=1):
        tab = flat.reshape(H + 1, H)  # [min(g, H), e]
        # min(g, s) = sum_{t=1}^{s} [g >= t]; A[s, e] = sum_{t<=s} #{g >= t}
        G = np.cumsum(tab[::-1], axis=0)[::-1]  # G[t, e] = #{g >= t}
        A = np.cumsum(G[1:], axis=0)  # A[s - 1, e] for s = 1 .. H
        for e in range(H):
            # H' = e + s for s = 1 .. H - e
            Nge[r, e + 1 :] += A[: H - e, e]
    Z = _ge_to_dist(Nge).T.copy()
    Z += T.Zb[:, : M + 1]
    Z[0] = 0
    return Z


def p_table(T: Tables) -> np.ndarray:
    """``P[H, m]`` for ``H = 0 .. Hmax`` (row 0 unused) and ``m = 0 .. rmax``."""
    H = T.params.Hmax
    M = T.rmax
    Nge = np.zeros((M + 2, H + 1), dtype=np.int64)
    Nge[0, :] = T.n_elements
    for r, row in enumerate(T.Pt[:M], start=1):
        Nge[r] = np.cumsum(row)
    P = _ge_to_dist(Nge).T.copy()
    P[0] = 0
    return P


def kappa_table(T: Tables) -> np.ndarray:
    """``K[j, m]``: elements with ``m`` primes in ``(p, p + (j / kden) log p]``, j <= kjmax."""
    J = T.params.kjmax
    M = T.rmax
    Nge = np.zeros((M + 2, J + 1), dtype=np.int64)
    Nge[0, :] = T.n_elements
    for r, row in enumerate(T.Kt[:M], start=1):
        Nge[r] = np.cumsum(row)[: J + 1]
    K = _ge_to_dist(Nge).T.copy()
    K[0] = 0
    return K

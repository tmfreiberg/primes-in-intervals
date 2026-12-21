"""A numba kernel for :func:`primes_in_intervals.gaps.window_tables` (``engine="numba"``).

It produces exactly the tables of the numpy code in :mod:`primes_in_intervals.gaps`,
which stays the reference: one pass over the elements, all ``r`` in an inner
loop, instead of one numpy pass per ``r``.  The logarithms come from
``numpy.log``, as in the reference, so the floating-point steps agree to the
last bit.  numba is in the optional ``research`` extra; without it this module
cannot be imported, and the numpy engine still works.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numba as nb
import numpy as np

if TYPE_CHECKING:  # pragma: no cover
    from primes_in_intervals.gaps import Tables

#: Rows kept for r in the dense scratch tables; more is an error, reported.
RLIM = 160

_ERR_GAP, _ERR_RLIM, _ERR_RCAP = 1, 2, 3


@nb.njit(cache=True, nogil=True)
def _kernel(
    P, n, b, logp, with_log, R, Dmax, H, kden, kjmax, logscale, logmax, rcap, gmax,
    Cin, Cover, Lh, Pt, Zt, Kt,
):  # fmt: skip
    """Add ``P[0 .. n-1]`` to the tables; return (z_interior_n, kappa_close, rtop, error)."""
    zint = 0
    close = 0
    rtop = 0
    rlim = Pt.shape[0] - 1
    for k in range(n):
        pk = P[k]
        nxt = P[k + 1]
        g = nxt - pk
        if g >= gmax:
            return zint, close, rtop, _ERR_GAP
        zin = nxt <= b + 1
        if zin:
            zint += g
        lp = logp[k] if with_log else 1.0
        # past these d, floor(logscale d / lp) >= logmax and (kden d) / lp > kjmax + 1
        # (with a margin of a whole unit, far beyond rounding), so no division is needed
        lbound = math.floor(logmax * lp / logscale) + 1 if with_log else 0
        kbound = math.floor((kjmax + 1) * lp / kden) + 1 if with_log else 0
        gz = g if g < H else H
        r = 1
        while True:
            if r > rcap:
                return zint, close, rtop, _ERR_RCAP
            d = P[k + r] - pk
            if r <= R:
                if d <= Dmax:
                    Cin[g, r, d] += 1
                else:
                    Cover[g, r] += 1
                if with_log:
                    if d > lbound:
                        Lh[r, logmax] += 1
                    else:
                        f = math.floor((logscale * float(d)) / lp)
                        if f >= logmax:
                            Lh[r, logmax] += 1
                        else:
                            Lh[r, int(f)] += 1
            e = d - g
            if e >= H:
                if r >= R:
                    break
                r += 1
                continue
            if r > rlim:
                return zint, close, rtop, _ERR_RLIM
            if r > rtop:
                rtop = r
            if d <= H:
                Pt[r, d] += 1
            if zin:
                Zt[gz, r, e] += 1
            if with_log and d <= kbound:
                u = (kden * float(d)) / lp
                if u <= kjmax + 1:
                    j = math.ceil(u)
                    if abs(u - round(u)) <= 1e-12 * u:
                        close += 1
                    Kt[r, int(j)] += 1
            r += 1
    return zint, close, rtop, 0


class Kernel:
    """Dense scratch tables for one window; ``finish`` moves them into the ``Tables``.

    ``C_r`` and the ``Z`` table are kept here with ``g`` first ([g, r, d] and
    [min(g, Hmax), r, e]): one element fixes ``g`` and steps through ``r``, so its
    increments stay within one block instead of one cache miss each.
    """

    def __init__(self, T: Tables) -> None:
        """Allocate the scratch tables for ``r = 1 .. RLIM``."""
        pr = T.params
        self.Cin = np.zeros((pr.Dmax + 1, pr.R + 1, pr.Dmax + 1), dtype=np.int64)
        self.Cover = np.zeros((pr.gmax, pr.R + 1), dtype=np.int64)
        self.Pt = np.zeros((RLIM + 1, pr.Hmax + 1), dtype=np.int64)
        self.Zt = np.zeros((pr.Hmax + 1, RLIM + 1, pr.Hmax), dtype=np.int64)
        self.Kt = np.zeros((RLIM + 1, pr.kjmax + 2), dtype=np.int64)
        self.rtop = 0

    def __call__(self, T: Tables, P: np.ndarray, n: int) -> None:
        """Add ``P[0 .. n-1]`` (followed by ``rcap + 1`` more) to ``T``."""
        pr = T.params
        if T.with_log:
            logp = np.log(P[:n].astype(np.float64))
        else:
            logp = np.zeros(1, dtype=np.float64)
        zint, close, rtop, err = _kernel(
            P, n, T.b, logp, T.with_log, pr.R, pr.Dmax, pr.Hmax, pr.kden, pr.kjmax,
            pr.logscale, pr.logmax, pr.rcap, pr.gmax,
            self.Cin, self.Cover, T.Lh, self.Pt, self.Zt, self.Kt,
        )  # fmt: skip
        if err == _ERR_GAP:
            raise RuntimeError(f"a gap >= gmax = {pr.gmax}")
        if err == _ERR_RLIM:
            raise RuntimeError(f"r > RLIM = {RLIM} needed; raise gaps_fast.RLIM")
        if err == _ERR_RCAP:
            raise RuntimeError(f"rcap = {pr.rcap} reached with counts still nonzero")
        T.n_elements += n
        T.z_interior_n += int(zint)
        T.kappa_close += int(close)
        self.rtop = max(self.rtop, int(rtop))

    def finish(self, T: Tables) -> None:
        """Move the scratch rows ``1 .. rtop`` into ``T``'s lists."""
        top = self.rtop
        T.Cin += self.Cin.transpose(1, 0, 2)
        T.Cover += self.Cover.T
        T.Pt = [self.Pt[r].copy() for r in range(1, top + 1)]
        T.Zt = [self.Zt[:, r, :].ravel().copy() for r in range(1, top + 1)]
        T.Kt = [self.Kt[r].copy() for r in range(1, top + 1)] if T.with_log else []

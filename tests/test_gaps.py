"""gaps.py against brute force: reference.py's independent sieve, and direct definitions."""

import math

import numpy as np
import pytest

from primes_in_intervals.gaps import (
    Elements,
    Params,
    kappa_table,
    p_table,
    window_tables,
    z_table,
)
from primes_in_intervals.reference import (
    overlap_reference_segment,
    prime_table,
    prime_table_segment,
)

# Small tables, and tiny sieve segments so that every segment boundary is crossed.
SMALL = Params(R=4, Dmax=40, Hmax=30, kjmax=40, logmax=300, rcap=64, seg_odds=97)
PRIMES = Elements("primes")


def _elements_upto(el, hi):
    if el.kind == "primes":
        return np.flatnonzero(prime_table_segment(0, hi)).astype(np.int64)
    n = np.arange(1, hi + 1, dtype=np.int64)
    return n[np.gcd(n, el.modulus) == 1]


def brute(a, b, el, pr):
    """Every table straight from the definitions."""
    S = _elements_upto(el, b + 2 * pr.tail)
    S = np.concatenate([S, np.full(pr.rcap + 2, 1 << 60, dtype=np.int64)])
    own = np.flatnonzero((S > a) & (S <= b))
    out = {"n": len(own)}
    H = pr.Hmax
    # C_r and the log histogram
    Cin = np.zeros((pr.R + 1, pr.Dmax + 1, pr.Dmax + 1), dtype=np.int64)
    Cover = np.zeros((pr.R + 1, pr.gmax), dtype=np.int64)
    Lh = np.zeros((pr.R + 1, pr.logmax + 1), dtype=np.int64)
    for k in own:
        g = S[k + 1] - S[k]
        for r in range(1, pr.R + 1):
            d = S[k + r] - S[k]
            if d <= pr.Dmax:
                Cin[r, g, d] += 1
            else:
                Cover[r, g] += 1
            if el.kind == "primes":
                f = math.floor(pr.logscale * d / math.log(S[k])) if d < 1 << 59 else pr.logmax
                Lh[r, min(f, pr.logmax)] += 1
    out.update(Cin=Cin, Cover=Cover, Lh=Lh)
    real = S[S < 1 << 59]

    def X(n, h):
        return int(np.searchsorted(real, n + h, "right") - np.searchsorted(real, n, "right"))

    Z = np.zeros((H + 1, pr.rcap + 2), dtype=np.int64)
    P = np.zeros((H + 1, pr.rcap + 2), dtype=np.int64)
    for h in range(1, H + 1):
        for n in range(a + 1, b + 1):
            Z[h, X(n, h)] += 1
        for k in own:
            P[h, X(int(S[k]), h)] += 1
    out.update(Z=Z, P=P)
    if el.kind == "primes":
        K = np.zeros((pr.kjmax + 1, pr.rcap + 2), dtype=np.int64)
        for j in range(1, pr.kjmax + 1):
            for k in own:
                p = int(S[k])
                x = j * math.log(p) / pr.kden
                K[j, X(p, math.floor(x))] += 1
        out["K"] = K
    return out


def _trim(A, M):
    assert not A[:, M + 1 :].any()
    return A[:, : M + 1]


def check(a, b, el=PRIMES, pr=SMALL, engine="numpy"):
    T = window_tables(a, b, el, pr, engine=engine)
    B = brute(a, b, el, pr)
    assert T.n_elements == B["n"]
    np.testing.assert_array_equal(T.Cin, B["Cin"])
    np.testing.assert_array_equal(T.Cover, B["Cover"])
    Z, P = z_table(T), p_table(T)
    M = Z.shape[1] - 1
    np.testing.assert_array_equal(Z, _trim(B["Z"], M))
    np.testing.assert_array_equal(P, _trim(B["P"], M))
    assert (Z[1:].sum(axis=1) == b - a).all()
    assert (P[1:].sum(axis=1) == T.n_elements).all()
    if el.kind == "primes":
        np.testing.assert_array_equal(T.Lh, B["Lh"])
        np.testing.assert_array_equal(kappa_table(T), _trim(B["K"], M))
        assert T.kappa_close == 0
    return T


@pytest.mark.parametrize(
    "a, b",
    [(0, 1), (0, 2), (0, 3), (13, 13), (23, 28), (0, 400), (89, 97), (1000, 1800), (5000, 5100)],
)
def test_primes_small_windows(a, b):
    check(a, b)


def test_primes_window_with_long_gap():
    # 1327 .. 1361 is the first gap of 34; a window ending inside it
    check(1300, 1340)


def test_primes_far_window():
    check(10**6 - 700, 10**6 + 300)


@pytest.mark.parametrize("y", [2, 3, 5, 7])
def test_coprime_one_period(y):
    el = Elements("coprime", y)
    check(0, el.modulus, el)


def test_coprime_13_partial():
    el = Elements("coprime", 13)
    check(29000, 30030, el)


def test_windows_add_up():
    whole = window_tables(0, 3000, PRIMES, SMALL)
    parts = window_tables(0, 1234, PRIMES, SMALL) + window_tables(1234, 3000, PRIMES, SMALL)
    for name in ("Cin", "Cover", "Lh", "Zb"):
        # Zb alone differs (the boundary at 1234 is counted directly in parts)
        if name != "Zb":
            np.testing.assert_array_equal(getattr(whole, name), getattr(parts, name))
    for f in (z_table, p_table, kappa_table):
        np.testing.assert_array_equal(f(whole), f(parts))


def test_windows_must_tile():
    with pytest.raises(ValueError, match="do not tile"):
        window_tables(0, 10, PRIMES, SMALL) + window_tables(11, 20, PRIMES, SMALL)


def test_z_matches_overlap_reference():
    pr = Params(R=2, Dmax=40, Hmax=60, kjmax=20, logmax=100, rcap=64, seg_odds=1000)
    T = window_tables(20000, 26000, PRIMES, pr)
    Z = z_table(T)
    for H in (1, 7, 30, 60):
        ref = overlap_reference_segment(20000, 26000, H)
        got = {m: int(c) for m, c in enumerate(Z[H]) if c}
        assert got == ref


def test_sieve_matches_reference():
    ref = np.flatnonzero(prime_table(200000))
    np.testing.assert_array_equal(PRIMES.between(0, 200001, seg_odds=1001), ref)
    lo = 10**12
    ref = lo + np.flatnonzero(prime_table_segment(lo, lo + 20000))
    np.testing.assert_array_equal(PRIMES.between(lo, lo + 20001), ref)


def test_pi_10_7():
    assert PRIMES.between(0, 10**7 + 1, seg_odds=1 << 20).size == 664579


def test_coprime_density():
    el = Elements("coprime", 13)
    assert el.modulus == 30030
    assert el.between(1, 30031).size == 5760  # phi(30030)


def test_bad_arguments():
    with pytest.raises(ValueError):
        Elements("squares")
    with pytest.raises(ValueError):
        Elements("coprime", 1)
    with pytest.raises(ValueError):
        Params(tail=10)
    with pytest.raises(ValueError):
        window_tables(5, 4, PRIMES, SMALL)

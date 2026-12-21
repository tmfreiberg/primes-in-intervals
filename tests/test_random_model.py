"""The random model of scripts/gap_histograms/random_model.py."""

import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "gap_histograms"))

from random_model import BLOCK, RandomModel  # noqa: E402

from primes_in_intervals.gaps import Params, p_table, window_tables, z_table  # noqa: E402

LO = 10**12


@pytest.mark.parametrize("y", [1, 2, 7, 50])
def test_same_primes_however_cut(y):
    m = RandomModel(y, seed=3)
    whole = m.between(LO, LO + 3 * BLOCK + 12345)
    cuts = [LO, LO + 1, LO + 777, LO + BLOCK - 5, LO + 2 * BLOCK + 9, LO + 3 * BLOCK + 12345]
    parts = np.concatenate([m.between(a, b) for a, b in zip(cuts, cuts[1:], strict=False)])
    np.testing.assert_array_equal(whole, parts)
    assert (
        RandomModel(y, seed=3).between(LO, LO + 1000).tolist() == m.between(LO, LO + 1000).tolist()
    )


@pytest.mark.parametrize("y", [2, 3, 13, 300])
def test_struck_classes_absent(y):
    m = RandomModel(y, seed=11)
    n = m.between(LO, LO + 2 * BLOCK)
    for p, c in m.classes:
        assert not np.any(n % p == c)
    assert len(m.classes) == len([p for p in range(2, y + 1) if all(p % d for d in range(2, p))])


@pytest.mark.parametrize("y", [1, 5, 1000])
def test_density(y):
    m = RandomModel(y, seed=5)
    N = 4 * 10**6
    count = m.between(LO, LO + N).size
    mean = N / math.log(LO)  # rho cancels: survivors rho N, each with probability 1/(rho log n)
    assert abs(count - mean) < 6 * math.sqrt(mean)


def test_seeds_differ_and_n0():
    assert (
        RandomModel(5, 0).between(LO, LO + 10**5).tolist()
        != RandomModel(5, 1).between(LO, LO + 10**5).tolist()
    )
    m = RandomModel(1000, 0)
    assert m.rho * math.log(m.n0) >= 1 > m.rho * math.log(m.n0 - 1)
    assert RandomModel(1, 0).n0 == 3


def test_window_tables_on_model():
    m = RandomModel(13, seed=2)
    pr = Params(seg_odds=1 << 16)
    T = window_tables(LO, LO + 3 * 10**5, m, pr)
    U = window_tables(LO, LO + 3 * 10**5, m, pr, engine="numba") if _numba() else T
    assert T.n_elements == m.between(LO + 1, LO + 3 * 10**5 + 1).size
    Z, P = z_table(T), p_table(T)
    assert (Z[1:].sum(axis=1) == 3 * 10**5).all() and (P[1:].sum(axis=1) == T.n_elements).all()
    np.testing.assert_array_equal(Z, z_table(U))
    np.testing.assert_array_equal(T.Cin, U.Cin)


def _numba():
    try:
        import numba  # noqa: F401
    except ImportError:
        return False
    return True

"""The numba engine against brute force and against the numpy engine (skipped without numba)."""

import numpy as np
import pytest

pytest.importorskip("numba")

from test_gaps import PRIMES, SMALL, check  # noqa: E402

from primes_in_intervals.gaps import (  # noqa: E402
    Elements,
    Params,
    kappa_table,
    p_table,
    window_tables,
    z_table,
)


@pytest.mark.parametrize(
    "a, b", [(0, 1), (0, 2), (0, 400), (23, 28), (1300, 1340), (5000, 5100), (10**6 - 700, 10**6)]
)
def test_numba_against_brute_force(a, b):
    check(a, b, engine="numba")


@pytest.mark.parametrize("y", [2, 5, 7])
def test_numba_coprime_against_brute_force(y):
    el = Elements("coprime", y)
    check(0, el.modulus, el, engine="numba")


@pytest.mark.parametrize(
    "a, b, el",
    [
        (0, 3 * 10**5, PRIMES),
        (10**12, 10**12 + 2 * 10**5, PRIMES),
        (0, 30030, Elements("coprime", 13)),
    ],
)
def test_numba_equals_numpy_full_size(a, b, el):
    pr = Params(seg_odds=1 << 14)
    A = window_tables(a, b, el, pr, engine="numpy")
    B = window_tables(a, b, el, pr, engine="numba")
    assert A.n_elements == B.n_elements and A.z_interior_n == B.z_interior_n
    assert A.kappa_close == B.kappa_close
    for name in ("Cin", "Cover", "Lh", "Zb"):
        np.testing.assert_array_equal(getattr(A, name), getattr(B, name))
    for f in (z_table, p_table) + ((kappa_table,) if el.kind == "primes" else ()):
        np.testing.assert_array_equal(f(A), f(B))


def test_unknown_engine():
    with pytest.raises(ValueError, match="engine"):
        window_tables(0, 10, PRIMES, SMALL, engine="fortran")

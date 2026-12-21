"""Compute the gap-histogram data (items 1-3 of the 2026-12-21 request), with checks and manifest.

Usage, from the repository root, with the research extra installed
(uv sync --locked --extra dev --extra research):

    uv run --locked python scripts/gap_histograms/run.py OUT item1 [--max-exp 12] [--far 12 16]
    uv run --locked python scripts/gap_histograms/run.py OUT item3 [--ys 13 17 19 23 29 31]

OUT is the output folder (one subfolder per item).  Item 2 comes from the same
pass as item 1 and is written to OUT/item2.  Everything is exact; see README.md
in each item folder for the definitions.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import math
import os
import platform
import sqlite3
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import primes_in_intervals as pii
from primes_in_intervals.gaps import (
    Elements,
    Params,
    Tables,
    kappa_table,
    p_table,
    window_tables,
    z_table,
)
from primes_in_intervals.reference import overlap_reference_segment, prime_table_segment

PARAMS = Params()  # R = 30, Dmax = 400, Hmax = 300, kappa = j/20 for j <= 120, logscale 1000
WORKERS = 6
PI_10 = {
    6: 78498,
    7: 664579,
    8: 5761455,
    9: 50847534,
    10: 455052511,
    11: 4118054813,
    12: 37607912018,
}
PAPER = Path("excluded/results/cumulative-2026-09")
DB = Path("data/primes_in_intervals_db")


# ---------------------------------------------------------------------------
# Provenance
# ---------------------------------------------------------------------------


def provenance() -> dict:
    """Commit, tree state, versions and machine, recorded with every file."""

    def git(*args: str) -> str:
        return subprocess.run(["git", *args], capture_output=True, text=True, check=True).stdout

    import numba

    dirty = [line for line in git("status", "--porcelain").splitlines() if line]
    return {
        "commit": git("rev-parse", "HEAD").strip(),
        "tree_clean": not dirty,
        "uncommitted": dirty,
        "package": importlib.metadata.version("primes-in-intervals"),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "numba": numba.__version__,
        "machine": platform.node(),
        "platform": platform.platform(),
        "cpu": platform.processor(),
        "workers": WORKERS,
        "engine": "numba (gaps_fast.py); numpy engine (gaps.py) is the reference",
        "prime_source": "segmented odd-only numpy sieve, primes_in_intervals.gaps.Elements",
    }


def sha256(path: Path) -> str:
    """SHA-256 of a file."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def params_dict(pr: Params) -> dict:
    """Return the table sizes, as recorded in the manifest."""
    return {
        "R": pr.R,
        "Dmax": pr.Dmax,
        "Hmax": pr.Hmax,
        "kappa": f"j/{pr.kden} for j = 1..{pr.kjmax}",
        "logbins": f"floor({pr.logscale} d / log p) for 0..{pr.logmax - 1}, overflow {pr.logmax}",
        "gmax": pr.gmax,
    }


# ---------------------------------------------------------------------------
# Parallel computation
# ---------------------------------------------------------------------------


def _job(args: tuple[int, int, Elements, Params]) -> tuple[Tables, float]:
    a, b, el, pr = args
    t = time.perf_counter()
    T = window_tables(a, b, el, pr, engine="numba")
    return T, time.perf_counter() - t


def run_parts(
    cuts: list[int], el: Elements, pr: Params, pool: ProcessPoolExecutor, snap: set[int]
) -> dict[int, tuple[Tables, float, float]]:
    """Tables of (cuts[0], c] for each c in snap (a subset of cuts), summed part by part.

    Returns {c: (tables, wall seconds since start, cpu seconds of the parts)}.
    """
    jobs = [(cuts[i], cuts[i + 1], el, pr) for i in range(len(cuts) - 1)]
    out: dict[int, tuple[Tables, float, float]] = {}
    total: Tables | None = None
    cpu = 0.0
    t0 = time.perf_counter()
    for (_, b, _, _), (T, dt) in zip(jobs, pool.map(_job, jobs), strict=True):
        total = T if total is None else total + T
        cpu += dt
        if b in snap:
            out[b] = (total, time.perf_counter() - t0, cpu)
            print(f"  ({cuts[0]}, {b}]: {total.n_elements} elements, {cpu:.0f} s cpu", flush=True)
    return out


def split(a: int, b: int, size: int) -> list[int]:
    """Cut points a = c_0 < ... < c_k = b, parts at most size long."""
    k = max(1, math.ceil((b - a) / size))
    return [a + (b - a) * i // k for i in range(k + 1)]


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------


def _csv(path: Path, header: str, cols: list[np.ndarray]) -> None:
    np.savetxt(path, np.column_stack(cols), fmt="%d", delimiter=",", header=header, comments="")


def write_window(T: Tables, d1: Path, d2: Path | None) -> list[Path]:
    """Write one window's files: item 1 (C_r, Z, P) to d1, item 2 (log bins, kappa) to d2."""
    pr = T.params
    d1.mkdir(parents=True, exist_ok=True)
    files = []
    Z, P = z_table(T), p_table(T)
    # C_r(g, d), sparse; d = Dmax + 1 stands for d > Dmax
    r, g, d = np.nonzero(T.Cin)
    ro, go = np.nonzero(T.Cover)
    rr = np.concatenate([r, ro])
    gg = np.concatenate([g, go])
    dd = np.concatenate([d, np.full(ro.size, pr.Dmax + 1)])
    cc = np.concatenate([T.Cin[r, g, d], T.Cover[ro, go]])
    order = np.lexsort((dd, gg, rr))
    _csv(d1 / "C_r.csv", "r,g,d,count", [rr[order], gg[order], dd[order], cc[order]])
    for name, A in (("Z", Z), ("P", P)):
        H, m = np.nonzero(A)
        _csv(d1 / f"{name}.csv", "H,m,count", [H, m, A[H, m]])
    np.savez_compressed(
        d1 / "tables.npz",
        a=T.a,
        b=T.b,
        n_elements=T.n_elements,
        z_interior_n=T.z_interior_n,
        Cin=T.Cin,
        Cover=T.Cover,
        Z=Z,
        P=P,
        Zt=np.array(T.Zt) if T.Zt else np.zeros((0, (pr.Hmax + 1) * pr.Hmax), np.int64),
        Pt=np.array(T.Pt) if T.Pt else np.zeros((0, pr.Hmax + 1), np.int64),
        Zb=T.Zb,
    )
    files += [d1 / "C_r.csv", d1 / "Z.csv", d1 / "P.csv", d1 / "tables.npz"]
    if d2 is not None:
        d2.mkdir(parents=True, exist_ok=True)
        r, f = np.nonzero(T.Lh)
        _csv(d2 / "logbins.csv", "r,bin,count", [r, f, T.Lh[r, f]])
        K = kappa_table(T)
        j, m = np.nonzero(K)
        with (d2 / "kappa.csv").open("w", newline="\n") as fh:
            fh.write("j,kappa,m,count\n")
            for jj, mm in zip(j.tolist(), m.tolist(), strict=True):
                fh.write(f"{jj},{jj / pr.kden:.2f},{mm},{K[jj, mm]}\n")
        np.savez_compressed(d2 / "tables.npz", Lh=T.Lh, K=K, kappa_close=T.kappa_close)
        files += [d2 / "logbins.csv", d2 / "kappa.csv", d2 / "tables.npz"]
    return files


# ---------------------------------------------------------------------------
# Checks
# ---------------------------------------------------------------------------


def sum_checks(T: Tables) -> dict:
    """Sum over m of Z(H, m) = N and of P(H, m) = number of elements, for every H."""
    Z, P = z_table(T), p_table(T)
    N = T.b - T.a
    return {
        "sum_m_Z_equals_N_all_H": bool((Z[1:].sum(axis=1) == N).all()),
        "sum_m_P_equals_count_all_H": bool((P[1:].sum(axis=1) == T.n_elements).all()),
        "kappa_close_calls": T.kappa_close,
    }


def brute_z_p(a: int, b: int, Hs: list[int]) -> dict:
    """Z and P for the primes in (a, b] straight from reference.py's sieve."""
    hmax = max(Hs)
    seg = prime_table_segment(a + 1, b + hmax)
    cum = np.concatenate([[0], np.cumsum(seg.astype(np.int64))])  # cum[j] = pi(a + j) - pi(a)
    ps = np.flatnonzero(seg[: b - a]) + 1  # primes in (a, b], as offsets from a
    out = {}
    for H in Hs:
        Zref = overlap_reference_segment(a, b, H)
        X = cum[ps + H] - cum[ps]
        v, c = np.unique(X, return_counts=True)
        out[H] = (Zref, {int(x): int(y) for x, y in zip(v, c, strict=True)})
    return out


def brute_check(T: Tables, Hs: list[int]) -> dict:
    """Compare Z and P of T with the brute-force counts."""
    Z, P = z_table(T), p_table(T)
    ok = True
    for H, (zr, pr_) in brute_z_p(T.a, T.b, Hs).items():
        ok &= {m: int(c) for m, c in enumerate(Z[H]) if c} == zr
        ok &= {m: int(c) for m, c in enumerate(P[H]) if c} == pr_
    return {"window": [T.a, T.b], "H": Hs, "Z_and_P_equal_brute_force": bool(ok)}


def coprime_brute_check(T: Tables, q: int, Hs: list[int]) -> dict:
    """Z and P over one period, straight from gcd(n, q) = 1."""
    Z, P = z_table(T), p_table(T)
    hmax = max(Hs)
    n = np.arange(1, q + hmax + 1, dtype=np.int64)
    cop = np.gcd(n, q) == 1
    cum = np.concatenate([[0], np.cumsum(cop)])  # cum[j] = #coprime in [1, j]
    a = np.arange(1, q + 1)
    ok = True
    for H in Hs:
        X = cum[a + H] - cum[a]
        z = dict(zip(*np.unique(X, return_counts=True), strict=True))
        p = dict(zip(*np.unique(X[cop[:q]], return_counts=True), strict=True))
        ok &= {m: int(c) for m, c in enumerate(Z[H]) if c} == {int(k): int(v) for k, v in z.items()}
        ok &= {m: int(c) for m, c in enumerate(P[H]) if c} == {int(k): int(v) for k, v in p.items()}
    return {"H": Hs, "Z_and_P_equal_gcd_brute_force": bool(ok)}


def engine_check(a: int, b: int, el: Elements) -> dict:
    """Compare the numba engine with the numpy reference engine, every table."""
    A = window_tables(a, b, el, PARAMS, engine="numpy")
    B = window_tables(a, b, el, PARAMS, engine="numba")
    same = all(np.array_equal(getattr(A, x), getattr(B, x)) for x in ("Cin", "Cover", "Lh", "Zb"))
    same &= all(np.array_equal(f(A), f(B)) for f in (z_table, p_table))
    if el.kind == "primes":
        same &= np.array_equal(kappa_table(A), kappa_table(B))
    return {"window": [a, b], "numba_equals_numpy_all_tables": bool(same)}


def paper_checks(Ts: dict[int, Tables]) -> list[dict]:
    """Z(H, m) against the nine exact M = 0 runs of the paper (excluded/results)."""
    out = []
    cases = [(10**7, [15, 45, 91]), (10**8, [17, 52, 105]), (10**9, [20, 59, 118])]
    for N, Hs in cases:
        if N not in Ts:
            continue
        Z = z_table(Ts[N])
        for H in Hs:
            raw = pii.read_dataset_json(PAPER / "raw" / f"N{N}_H{H}.json")
            ref = {int(m): int(v) for m, v in raw["data"][N].items() if v}
            got = {m: int(c) for m, c in enumerate(Z[H]) if c}
            out.append({"N": N, "H": H, "Z_equals_paper_run": got == ref})
    return out


def db_checks() -> list[dict]:
    """Z(H, m) against the overlap windows of the tracked database."""
    con = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
    out = []
    for M in (485065195, 1318715734):
        upper = con.execute(
            "SELECT max(upper_bound) FROM overlap_raw WHERE lower_bound=?", (M,)
        ).fetchone()[0]
        rows = con.execute(
            "SELECT * FROM overlap_raw WHERE lower_bound=? AND upper_bound=?", (M, upper)
        ).fetchall()
        T = window_tables(M, upper, Elements("primes"), PARAMS, engine="numba")
        Z = z_table(T)
        for row in rows:
            H = row[2]
            ref = {m: v for m, v in enumerate(row[3:]) if v}
            got = {m: int(c) for m, c in enumerate(Z[H]) if c}
            out.append({"window": [M, upper], "H": H, "Z_equals_database": got == ref})
    return out


# ---------------------------------------------------------------------------
# Items
# ---------------------------------------------------------------------------


def label(x: int) -> str:
    """10**k as 1e{k}, anything else as is."""
    k = round(math.log10(x)) if x > 0 else 0
    return f"1e{k}" if x > 0 and 10**k == x else str(x)


def record(files: list[Path], out: Path, base: dict) -> list[dict]:
    """Manifest entries for the files of one window."""
    return [{"file": f.relative_to(out).as_posix(), "sha256": sha256(f), **base} for f in files]


README_COMMON = """
## Conventions

All counts are exact integers. A window is (M, M + N], written M{{M}}_N{{N}}
(1e12 = 10^12). For the elements p_1 < p_2 < ... ({elements}),
g_k = p_{{k+1}} - p_k and d_{{k,r}} = p_{{k+r}} - p_k. The p_{{k+r}} beyond the
window are the true ones. manifest.json lists every file with its window,
parameters, element count, commit, versions, machine, run time and SHA-256,
and the checks that were run.
"""

README_1 = (
    """# Item 1: joint gap histograms, and the tables Z and P
"""
    + README_COMMON
    + """
## Files, per window folder

- C_r.csv (r, g, d, count): C_r(g, d) = #{{k : p_k in the window, g_k = g,
  d_{{k,r}} = d}} for r = 1..{R}, d <= {Dmax}; d = {Dover} is the overflow bin,
  d > {Dmax} (one per g). Only nonzero cells are listed.
- Z.csv (H, m, count): Z(H, m) = #{{n in (M, M + N] : pi(n + H) - pi(n) = m}},
  H = 1..{Hmax}, every m that occurs (nonzero counts listed).
- P.csv (H, m, count): P(H, m) = #{{p in (M, M + N] : pi(p + H) - pi(p) = m}}.
- tables.npz: the same as arrays (Cin[r, g, d], Cover[r, g], Z[H, m], P[H, m])
  and the intermediate tallies.

Z is exact for every H <= {Hmax}, but it is NOT a function of C_r with
Dmax = {Dmax}: an integer n in the gap [p_k, p_{{k+1}}) has at least r primes in
(n, n + H] exactly when n >= p_{{k+r}} - H, so the number of such n is
max(0, min(g, H - e)) with e = p_{{k+r}} - p_{{k+1}} = d - g. That is positive
for some d > Dmax whenever g > Dmax - H. Z is built from an exact table of
(min(g, {Hmax}), e) for e < {Hmax} instead; the partial gaps at both ends of the
window are counted integer by integer.
"""
)

README_2 = (
    """# Item 2: the local normalization
"""
    + README_COMMON
    + """
## Files, per window folder

- logbins.csv (r, bin, count): for r = 1..{R}, the number of p_k in the window
  with floor({logscale} d_{{k,r}} / log p_k) = bin, natural log in double precision,
  computed as ({logscale} * d) / log p; bins 0..{lmax1}, and bin {logmax} for every
  value >= {logmax}.
- kappa.csv (j, kappa, m, count): #{{p_k in the window :
  pi(p_k + kappa log p_k) - pi(p_k) = m}} for kappa = j/{kden}, j = 1..{kjmax}
  (0.05 .. 6.00). Since pi(p + x) - pi(p) >= r exactly when d_{{k,r}} <= x, this
  is decided by (kden d) / log p <= j in double precision. "kappa_close_calls"
  in the manifest counts the comparisons within 1e-12 (relative) of a tie,
  which double precision could in principle get wrong; see the checks.
- tables.npz: Lh[r, bin] and K[j, m] as arrays.
"""
)

README_3 = (
    """# Item 3: integers coprime to a primorial, one full period
"""
    + README_COMMON
    + """
Here the elements are the integers coprime to q = prod_{{p <= y}} p, and the
window is one period (0, q]: n runs over all residues a mod q (as 1..q), and
the counts are exact over the period, so divided by q (Z) or phi(q) (P) they
are the exact proportions.

## Files, per folder y{{y}}

- C_r.csv, Z.csv, P.csv, tables.npz: as in item 1, with "prime" read as
  "integer coprime to q". Z(H, m) counts the residues a with exactly m of
  a + 1, ..., a + H coprime to q; P(H, m) the same over the reduced residues a.
"""
)


def write_readmes(out: Path, items: list[str]) -> None:
    """Write README.md into each item folder."""
    pr = PARAMS
    fmt = {
        "R": pr.R,
        "Dmax": pr.Dmax,
        "Dover": pr.Dmax + 1,
        "Hmax": pr.Hmax,
        "logscale": pr.logscale,
        "logmax": pr.logmax,
        "lmax1": pr.logmax - 1,
        "kden": pr.kden,
        "kjmax": pr.kjmax,
    }
    texts = {
        "item1": (README_1, "the primes"),
        "item2": (README_2, "the primes"),
        "item3": (README_3, "the integers coprime to q"),
    }
    for item in items:
        text, elements = texts[item]
        (out / item).mkdir(parents=True, exist_ok=True)
        (out / item / "README.md").write_text(text.format(elements=elements, **fmt))


def item1(out: Path, max_exp: int, far: list[int], far_n: int, prov: dict) -> None:
    """Items 1 and 2: (0, 10^k] for k = 6..max_exp, and (10^k, 10^k + far_n] for k in far."""
    write_readmes(out, ["item1", "item2"])
    el = Elements("primes")
    entries: dict[str, list[dict]] = {"item1": [], "item2": []}
    checks: list[dict] = []
    print("checks: database windows, brute force, engines", flush=True)
    checks += db_checks()
    with ProcessPoolExecutor(WORKERS) as pool:
        # initial segments: one pass, snapshots at each power of ten
        cuts = [0, 10**6]
        for k in range(6, max_exp):
            cuts += split(10**k, 10 ** (k + 1), 25 * 10**8)[1:]
        snaps = {10**k for k in range(6, max_exp + 1)}
        print(f"(0, 10^{max_exp}]: {len(cuts) - 1} parts", flush=True)
        res = run_parts(cuts, el, PARAMS, pool, snaps)
        Ts = {N: v[0] for N, v in res.items()}
        checks += paper_checks(Ts)
        for N, (T, wall, cpu) in sorted(res.items()):
            k = round(math.log10(N))
            name = f"M0_N{label(N)}"
            files = write_window(T, out / "item1" / name, out / "item2" / name)
            c = {
                "window": [0, N],
                "pi_N": T.n_elements,
                "pi_N_known": PI_10.get(k),
                "pi_N_matches_known": T.n_elements == PI_10.get(k),
                **sum_checks(T),
            }
            if N <= 10**7:
                c["brute_force"] = brute_check(T, [1, 10, 100, 300])
            checks.append(c)
            base = {
                "window": [0, N],
                "n_primes": T.n_elements,
                "params": params_dict(PARAMS),
                "wall_s_from_start": round(wall, 1),
                "cpu_s": round(cpu, 1),
                **prov,
            }
            for f in files:
                key = "item1" if "item1" in f.parts else "item2"
                entries[key] += record([f], out / key, base)
            del T
        # windows away from 0
        far_pr = Params(seg_odds=1 << 27)
        for k in far:
            M, N = 10**k, far_n
            print(f"(10^{k}, 10^{k} + {N}]", flush=True)
            res = run_parts(split(M, M + N, 5 * 10**8), el, far_pr, pool, {M + N})
            T, wall, cpu = res[M + N]
            name = f"M{label(M)}_N{label(N)}"
            files = write_window(T, out / "item1" / name, out / "item2" / name)
            sub = (M, M + 10**6)
            Tsub = window_tables(*sub, el, PARAMS, engine="numba")
            checks.append(
                {
                    "window": [M, M + N],
                    "n_primes": T.n_elements,
                    **sum_checks(T),
                    "brute_force_subwindow": brute_check(Tsub, [1, 100, 300]),
                    "engines_subwindow": engine_check(M, M + 2 * 10**5, el),
                }
            )
            base = {
                "window": [M, M + N],
                "n_primes": T.n_elements,
                "params": params_dict(PARAMS),
                "wall_s": round(wall, 1),
                "cpu_s": round(cpu, 1),
                **prov,
            }
            for f in files:
                key = "item1" if "item1" in f.parts else "item2"
                entries[key] += record([f], out / key, base)
    checks.append(engine_check(0, 10**6, el))
    for key in ("item1", "item2"):
        (out / key).mkdir(parents=True, exist_ok=True)
        manifest = {"files": entries[key], "checks": checks}
        (out / key / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    print(json.dumps(checks, indent=1), flush=True)


def item3(out: Path, ys: list[int], prov: dict) -> None:
    """Item 3: integers coprime to q = prod_{p <= y} p, over one period (0, q]."""
    write_readmes(out, ["item3"])
    entries: list[dict] = []
    checks: list[dict] = []
    with ProcessPoolExecutor(WORKERS) as pool:
        for y in ys:
            el = Elements("coprime", y)
            q = el.modulus
            print(f"y = {y}, q = {q}", flush=True)
            res = run_parts(split(0, q, 10**9), el, PARAMS, pool, {q})
            T, wall, cpu = res[q]
            files = write_window(T, out / "item3" / f"y{y}", None)
            phi = math.prod(p - 1 for p in range(2, y + 1) if all(p % d for d in range(2, p)))
            c = {"y": y, "q": q, "phi_q": phi, "count_equals_phi": T.n_elements == phi}
            c.update(sum_checks(T))
            c.pop("kappa_close_calls")
            if q <= 10**7:
                c["engines"] = engine_check(0, q, el)
                c["brute_force"] = coprime_brute_check(T, q, [1, 50, 300])
            checks.append(c)
            base = {
                "y": y,
                "q": q,
                "window": [0, q],
                "n_coprime": T.n_elements,
                "params": params_dict(PARAMS),
                "wall_s": round(wall, 1),
                "cpu_s": round(cpu, 1),
                **prov,
            }
            entries += record(files, out / "item3", base)
    manifest = {"files": entries, "checks": checks}
    (out / "item3" / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    print(json.dumps(checks, indent=1), flush=True)


README_4 = (
    """# Item 4: the random model
"""
    + README_COMMON
    + """
Here the elements are the model primes of one realization, defined in
scripts/gap_histograms/random_model.py (at the commit in the manifest): level y,
q = prod_{{p <= y}} p, rho = prod_{{p <= y}} (1 - 1/p); a uniformly random class
c_p mod p struck out for each prime p <= y; each surviving n >= n0 (n0 the least
integer >= 3 with rho log n0 >= 1) kept with probability 1/(rho log n),
independently. y = 1 is Cramer's model. Window (10^12, 10^12 + 10^9].

Every random choice is a function of (seed, n), so each realization can be
regenerated exactly from the seeds recorded in the manifest ("realization":
the SeedSequence entropies, the Philox key, the struck classes, rho and n0).

## Files, per folder y{{y}}/seed{{s}}

- C_r.csv, Z.csv, P.csv, tables.npz: as in item 1, with "prime" read as "model
  prime", for that one realization (not pooled).
"""
)

LEVELS = [1, 2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 50, 100, 300, 1000]


def _model_job(args: tuple[int, int, int, int]) -> tuple[int, int, Tables, float]:
    from random_model import RandomModel

    y, seed, a, b = args
    t = time.perf_counter()
    T = window_tables(a, b, RandomModel(y, seed), PARAMS, engine="numba")  # type: ignore[arg-type]
    return y, seed, T, time.perf_counter() - t


def item4(out: Path, levels: list[int], seeds: int, n: int, prov: dict) -> None:
    """Item 4: the random model at each level, seeds 0 .. seeds - 1, window (10^12, 10^12 + n]."""
    from random_model import RandomModel

    (out / "item4").mkdir(parents=True, exist_ok=True)
    (out / "item4" / "README.md").write_text(README_4.format(elements="the model primes"))
    a, b = 10**12, 10**12 + n
    entries: list[dict] = []
    checks: list[dict] = []
    for y in levels:  # numba against numpy on a sub-window, seed 0 of each level
        el = RandomModel(y, 0)
        c = engine_check(a, a + 2 * 10**5, el)  # type: ignore[arg-type]
        checks.append({"y": y, "seed": 0, **c})
    jobs = [(y, s, a, b) for y in levels for s in range(seeds)]
    t0 = time.perf_counter()
    with ProcessPoolExecutor(WORKERS) as pool:
        for y, s, T, dt in pool.map(_model_job, jobs):
            files = write_window(T, out / "item4" / f"y{y}" / f"seed{s:02d}", None)
            c = {"y": y, "seed": s, "n_model_primes": T.n_elements, **sum_checks(T)}
            c.pop("kappa_close_calls")
            checks.append(c)
            base = {
                "window": [a, b],
                "n_model_primes": T.n_elements,
                "realization": RandomModel(y, s).describe(),
                "params": params_dict(PARAMS),
                "cpu_s": round(dt, 1),
                **prov,
            }
            entries += record(files, out / "item4", base)
            print(f"  y={y} seed={s}: {T.n_elements} model primes, {dt:.0f} s", flush=True)
    manifest = {
        "files": entries,
        "checks": checks,
        "wall_s": round(time.perf_counter() - t0, 1),
    }
    (out / "item4" / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    bad = [c for c in checks if not all(v for k, v in c.items() if isinstance(v, bool))]
    print(f"{len(checks)} checks, {len(bad)} failed: {bad}", flush=True)


def main() -> None:
    """Parse the arguments and run one item."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("out", type=Path)
    ap.add_argument("item", choices=["item1", "item3", "item4"])
    ap.add_argument("--max-exp", type=int, default=12)
    ap.add_argument("--far", type=int, nargs="*", default=[12, 13, 14, 15, 16])
    ap.add_argument("--far-n", type=int, default=10**10)
    ap.add_argument("--ys", type=int, nargs="*", default=[13, 17, 19, 23, 29, 31])
    ap.add_argument("--levels", type=int, nargs="*", default=LEVELS)
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--model-n", type=int, default=10**9)
    ap.add_argument("--allow-dirty", action="store_true")
    args = ap.parse_args()
    prov = provenance()
    if not prov["tree_clean"] and not args.allow_dirty:
        sys.exit(f"uncommitted changes, so the commit hash would not describe the code: {prov}")
    t = time.perf_counter()
    if args.item == "item1":
        item1(args.out, args.max_exp, args.far, args.far_n, prov)
    elif args.item == "item3":
        item3(args.out, args.ys, prov)
    else:
        item4(args.out, args.levels, args.seeds, args.model_n, prov)
    print(f"done in {time.perf_counter() - t:.0f} s on pid {os.getpid()}")


if __name__ == "__main__":
    main()

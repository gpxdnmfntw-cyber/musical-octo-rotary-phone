"""Fission-product decay-heat summation (Bateman equations) from ENDF-6 decay and yield data.

Model
-----
Fission products are created at t=0 with the independent yields Y_i of one fission (fission pulse). With N the vector
of atoms per fission of the radioactive nuclides,

    dN/dt = A N,   N(0) = Y,   A_ii = -lambda_i,   A_ji = lambda_i * b_{i->j}  (b = branching ratio),

and the pulse decay power of component c (beta = light particles, gamma = electromagnetic, heavy = alpha/n/recoil) is

    f_c(t) = sum_i E_{c,i} lambda_i N_i(t)        [eV/s per fission].

Stable nuclides are sinks and are dropped. A is lower triangular in a topological order (the decay graph is acyclic,
which is checked), so its eigenvalues are -lambda_i, and A is a Metzler matrix: exp(A t) >= 0 entrywise.

Nuclides with a half-life below `t_short` (default 1e-5 s, i.e. far below the first output time 0.1 s) are collapsed:
their yield, and every branch that feeds them, is passed on at once to their (non-short) descendants. This removes
rates up to 1e22 /s from A; the effect on f(t >= 0.1 s) is of relative order lambda_daughter * t_short. For the
ENDF/B-VIII.0 yields of the four cases it removes a single nuclide (Fe-72, T1/2 = 1.5e-7 s, yield ~1e-12).

Time integration (why this method)
----------------------------------
The rates span lambda ~ 1e-20 .. 7e4 /s and the output times 0.1 .. 1e9 s, so ||A t|| reaches 1e13: the problem is far
too stiff for explicit methods and too long for a single Krylov/Taylor approximation. We use the semigroup property
on the geometric time grid t_k = t0 * 2^(k/m):

    exp(A t0 2^(i/m + j)) = ( exp(A t0 2^(i/m)) )^(2^j),

i.e. m dense matrix exponentials (scipy.linalg.expm, scaling and squaring with Pade, Al-Mohy & Higham 2009) for the
base times t0 * 2^(i/m), i = 0..m-1, and one matrix squaring per further output time. Each N(t_k) = exp(A t_k) Y is
computed from t = 0 (no accumulation of step errors). Because exp(A t) is entrywise non-negative, all squarings are
products of non-negative matrices, which have small *componentwise* relative rounding errors (no cancellation).
Error bound: the base Pade step (Al-Mohy & Higham) is accurate only in norm, i.e. to about u = 1.1e-16 relative to
||exp(A t_base)|| ~ 1, and each squaring doubles the relative error of the entries it is built from, so after j
squarings the error is about 2^j u = (t / t_base) u, i.e. up to ~1e-6 relative at t = 1e9 s with t_base = 0.1 s
(5e-8 observed for the two-member chain, 9e-7 against BDF for the full chain). This is far below the fit errors.
Tiny negative entries that the base step could produce are reported and set to zero (none occurred). The result is
checked in `selftest.py` against an implicit stiff ODE solver (BDF, rtol 1e-10), against the closed-form Bateman
solution of a two-member chain, and against a different base time step.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.linalg import expm

from endf import DecayData, product_za, read_decay

EV = 1.602176634e-19  # J per eV (exact, SI 2019)


@dataclass
class Chain:
    keys: list[tuple[int, int]]  # radioactive, non-short nuclides (ZA, isomer)
    lam: np.ndarray  # decay constants, 1/s
    A: np.ndarray  # dense decay matrix
    e_beta: np.ndarray  # eV per decay
    e_gamma: np.ndarray
    e_heavy: np.ndarray
    collapse: dict  # short-lived key -> {long key or 'sink': weight}
    feed: dict  # key -> {product key or 'sink': weight} (after collapse)
    notes: list[str]


def load_library(decay_dir: Path) -> dict[tuple[int, int], DecayData]:
    lib = {}
    for p in sorted(Path(decay_dir).glob("dec-*.endf")):
        d = read_decay(p)
        if d.key in lib:
            raise ValueError(f"duplicate decay data for {d.key}")
        lib[d.key] = d
    return lib


def build_chain(lib: dict, roots: set[tuple[int, int]], t_short: float = 1e-5) -> Chain:
    """Decay chain of all radioactive nuclides reachable from `roots` (the fission products with a yield)."""
    notes: list[str] = []
    missing_products: dict = {}

    def products(key) -> dict:
        d = lib[key]
        out: dict = {}
        for m in d.modes:
            za = product_za(d.za, m.rtyp)
            if za is None:
                out["sink"] = out.get("sink", 0.0) + m.br
                continue
            pk = (za, m.rfs)
            if pk not in lib:
                if (za, 0) in lib:  # isomer not evaluated: use the ground state
                    missing_products[pk] = "ground"
                    pk = (za, 0)
                else:
                    missing_products[pk] = "sink"
                    pk = "sink"
            out[pk] = out.get(pk, 0.0) + m.br
        tot = sum(out.values())
        if tot <= 0:
            return {"sink": 1.0}
        return {k: v / tot for k, v in out.items()}  # normalise the branching ratios

    def is_short(key) -> bool:
        d = lib[key]
        return (not d.stable) and d.half_life < t_short

    @lru_cache(maxsize=None)
    def effective(key) -> tuple:
        """Products of `key` with short-lived intermediates collapsed: ((product, weight), ...)."""
        out: dict = {}
        for pk, w in products(key).items():
            if pk != "sink" and lib[pk].stable:
                pk = "sink"
            if pk != "sink" and is_short(pk):
                for qk, v in effective(pk):
                    out[qk] = out.get(qk, 0.0) + w * v
            else:
                out[pk] = out.get(pk, 0.0) + w
        return tuple(sorted(out.items(), key=lambda kv: str(kv[0])))

    # closure of reachable radioactive, non-short nuclides
    collapse = {}
    keep: set = set()
    stack = []
    for r in roots:
        if r not in lib or lib[r].stable:
            continue
        if is_short(r):
            collapse[r] = dict(effective(r))
            stack.extend(k for k in collapse[r] if k != "sink")
        else:
            stack.append(r)
    while stack:
        k = stack.pop()
        if k in keep:
            continue
        keep.add(k)
        for pk, _w in effective(k):
            if pk != "sink" and pk not in keep:
                stack.append(pk)

    # topological order (Kahn); fails if the graph has a cycle
    succ = {k: [pk for pk, _ in effective(k) if pk != "sink"] for k in keep}
    indeg = {k: 0 for k in keep}
    for k in keep:
        for pk in succ[k]:
            indeg[pk] += 1
    order = sorted([k for k in keep if indeg[k] == 0])
    topo = []
    while order:
        k = order.pop(0)
        topo.append(k)
        for pk in succ[k]:
            indeg[pk] -= 1
            if indeg[pk] == 0:
                order.append(pk)
    if len(topo) != len(keep):
        raise ValueError("decay graph has a cycle")

    idx = {k: i for i, k in enumerate(topo)}
    n = len(topo)
    lam = np.array([lib[k].lam for k in topo])
    A = np.diag(-lam)
    feed = {}
    for k in topo:
        feed[k] = dict(effective(k))
        for pk, w in feed[k].items():
            if pk != "sink":
                A[idx[pk], idx[k]] += lam[idx[k]] * w
    e_beta = np.array([lib[k].e_lp for k in topo])
    e_gamma = np.array([lib[k].e_em for k in topo])
    e_heavy = np.array([lib[k].e_hp for k in topo])
    zero_e = [k for k in topo if e_beta[idx[k]] == 0 and e_gamma[idx[k]] == 0 and e_heavy[idx[k]] == 0]
    notes.append(f"{n} radioactive nuclides in the chain (t_short = {t_short:g} s); "
                 f"{len(collapse)} short-lived fission products collapsed")
    notes.append(f"{len(zero_e)} chain nuclides without evaluated decay energies: {zero_e}")
    notes.append(f"decay products not in the library: {len(missing_products)} "
                 f"({sum(1 for v in missing_products.values() if v == 'ground')} isomers mapped to the ground state)")
    return Chain(keys=topo, lam=lam, A=A, e_beta=e_beta, e_gamma=e_gamma, e_heavy=e_heavy,
                 collapse=collapse, feed=feed, notes=notes)


def initial_vector(chain: Chain, lib: dict, yields: dict) -> tuple[np.ndarray, dict]:
    """Atoms per fission at t=0 (independent yields, short-lived ones collapsed) and a bookkeeping summary."""
    idx = {k: i for i, k in enumerate(chain.keys)}
    y0 = np.zeros(len(chain.keys))
    lost = {"not_in_library": 0.0, "stable": 0.0, "sink": 0.0}
    for key, (y, _dy) in yields.items():
        if key not in lib and (key[0], 0) in lib:
            key = (key[0], 0)
        if key not in lib:
            lost["not_in_library"] += y
            continue
        if lib[key].stable:
            lost["stable"] += y
            continue
        targets = chain.collapse.get(key, {key: 1.0})
        for tk, w in targets.items():
            if tk == "sink":
                lost["sink"] += y * w
            else:
                y0[idx[tk]] += y * w
    return y0, lost


def time_grid(t0: float, t1: float, m: int) -> np.ndarray:
    kmax = int(math.ceil(m * math.log2(t1 / t0)))
    return t0 * 2.0 ** (np.arange(kmax + 1) / m)


def pulse_inventory(chain: Chain, Y: np.ndarray, t0: float = 0.1, t1: float = 1e9, m: int = 16):
    """N(t_k) for the geometric grid t_k = t0 * 2^(k/m) up to >= t1; Y may have several columns.

    Returns (t, N) with N of shape (len(t), n, ncol) and the most negative entry clipped from the base exponentials.
    """
    Y = np.atleast_2d(Y.T).T
    t = time_grid(t0, t1, m)
    N = np.empty((len(t), Y.shape[0], Y.shape[1]))
    clipped = 0.0
    for i in range(m):
        E = expm(chain.A * (t0 * 2.0 ** (i / m)))
        clipped = min(clipped, float(E.min()))
        np.maximum(E, 0.0, out=E)
        k = i
        while k < len(t):
            N[k] = E @ Y
            k += m
            if k < len(t):
                E = E @ E
    return t, N, clipped


def powers(chain: Chain, N: np.ndarray) -> dict[str, np.ndarray]:
    """Decay power components [eV/s per fission] for inventories N (..., n, ncol)."""
    a = chain.lam[:, None]
    return {
        "beta": np.einsum("i,kic->kc", chain.e_beta, a * N),
        "gamma": np.einsum("i,kic->kc", chain.e_gamma, a * N),
        "heavy": np.einsum("i,kic->kc", chain.e_heavy, a * N),
    }


def total_energy(chain: Chain, Y: np.ndarray) -> dict[str, np.ndarray]:
    """Exact integral of f_c over (0, inf) [eV per fission]: E_c^T Lambda (-A)^-1 Y (triangular solve)."""
    from scipy.linalg import solve_triangular
    Y = np.atleast_2d(Y.T).T
    decays = chain.lam[:, None] * solve_triangular(-chain.A, Y, lower=True)
    return {"beta": chain.e_beta @ decays, "gamma": chain.e_gamma @ decays, "heavy": chain.e_heavy @ decays,
            "decays": decays}


def cumulative_yields(chain: Chain, Y: np.ndarray) -> dict[tuple[int, int], float]:
    """Computed cumulative yields (number of decays of each chain nuclide per fission)."""
    d = total_energy(chain, Y)["decays"][:, 0]
    return dict(zip(chain.keys, d))

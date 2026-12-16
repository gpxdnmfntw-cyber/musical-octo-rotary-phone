"""Checks of the summation solver (run: python -I selftest.py <data_root>).

1. Two-member chain vs the closed-form Bateman solution (U-239 -> Np-239 with library half-lives).
2. Full U-235 thermal fission-product chain vs an implicit stiff ODE solver (BDF, rtol 1e-10) at selected times.
3. A different base exponential (t0 = 0.05 s instead of 0.1 s) gives the same f(t) at shared times.
4. Exact energy integral vs quadrature of f(t) on the grid (consistency of the inventory with (-A)^-1).
(The short-lived collapse, t_short = 1e-5 s, removes a single fission product from the chains of all four cases,
Fe-72 with T1/2 = 1.5e-7 s and a U-235 thermal yield of 7e-13; no chain nuclide has a half-life between 1e-5 s and
6 ms, so a threshold comparison would be vacuous and is not made.)
Each check prints its maximum relative difference and PASS/FAIL against a stated tolerance.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp
from scipy.sparse import csr_matrix

sys.path.insert(0, str(Path(__file__).resolve().parent))

from endf import read_decay, read_yields  # noqa: E402
from summation import (Chain, build_chain, initial_vector, load_library, powers,  # noqa: E402
                       pulse_inventory, total_energy)

RESULTS: list[bool] = []


def report(name: str, err: float, tol: float) -> None:
    ok = err <= tol
    RESULTS.append(ok)
    print(f"{'PASS' if ok else 'FAIL'}  {name}: max rel. diff {err:.2e} (tol {tol:.0e})")


def check_two_member(decay_dir: Path) -> None:
    u = read_decay(decay_dir / "dec-092_U_239.endf")
    npd = read_decay(decay_dir / "dec-093_Np_239.endf")
    l1, l2 = u.lam, npd.lam
    A = np.array([[-l1, 0.0], [l1, -l2]])
    ch = Chain(keys=[u.key, npd.key], lam=np.array([l1, l2]), A=A, e_beta=np.ones(2), e_gamma=np.zeros(2),
               e_heavy=np.zeros(2), collapse={}, feed={}, notes=[])
    t, N, _ = pulse_inventory(ch, np.array([1.0, 0.0]), t0=0.1, t1=1e8, m=4)
    n1 = np.exp(-l1 * t)
    n2 = l1 / (l2 - l1) * (np.exp(-l1 * t) - np.exp(-l2 * t))
    s1, s2 = n1 > 1e-250, n2 > 1e-250
    err = max(np.max(np.abs(N[s1, 0, 0] / n1[s1] - 1)), np.max(np.abs(N[s2, 1, 0] / n2[s2] - 1)))
    # Rounding: j squarings multiply the relative error of the base exponential by 2^j = t / t_base, so the
    # expected bound is about (t_end / t0) * u = 1e9 * 1.1e-16 ~ 1e-7..1e-6 (relative).
    report("U-239/Np-239 chain vs closed-form Bateman (0.1 s..1e8 s)", err, 1e-6)


def check_full_chain(lib: dict, ys: dict) -> Chain:
    ch = build_chain(lib, set(ys))
    y0, _ = initial_vector(ch, lib, ys)
    t, N, clipped = pulse_inventory(ch, y0, t0=0.1, t1=1e9, m=1)
    P = powers(ch, N)
    f = P["beta"][:, 0] + P["gamma"][:, 0]
    pick = [0, 3, 7, 10, 14, 17, 20, 24, 27, len(t) - 1]
    J = csr_matrix(ch.A)
    sol = solve_ivp(lambda _t, x: J @ x, (0.0, t[-1]), y0, method="BDF", t_eval=t[pick], rtol=1e-10,
                    atol=1e-30, jac=J)
    Nb = sol.y.T
    fb = (Nb * ch.lam) @ (ch.e_beta + ch.e_gamma)
    # the global error of BDF with rtol 1e-10 over ~4e4 steps is of order 1e-7..1e-6
    report("full U-235 chain: squaring vs BDF (f(t), 10 times 0.1 s..1e9 s)", float(np.max(np.abs(f[pick] / fb - 1))),
           1e-5)
    print(f"      most negative entry clipped from base exponentials: {clipped:.1e}")

    # a different base exponential (t0 = 0.05 s, one more squaring) at the shared times 0.1 s * 2^k
    t5, N5, _ = pulse_inventory(ch, y0, t0=0.05, t1=1e9, m=1)
    f5 = (N5[1:, :, 0] * ch.lam) @ (ch.e_beta + ch.e_gamma)
    n = min(len(f5), len(f))
    # bound (t_end / t0) u = 2e10 * 1.1e-16 ~ 2e-6 for the t0 = 0.05 s path
    report("base step t0 = 0.05 s vs 0.1 s at shared times", float(np.max(np.abs(f5[:n] / f[:n] - 1))), 5e-6)
    t4, N4, _ = pulse_inventory(ch, y0, t0=0.1, t1=1e9, m=4)

    # energy over (0.1 s, t_end): exact from (-A)^-1 vs trapezoid in log t on the m=4 grid
    from scipy.linalg import solve_triangular
    e = ch.e_beta + ch.e_gamma
    exact = e @ (ch.lam * solve_triangular(-ch.A, N4[0, :, 0] - N4[-1, :, 0], lower=True))
    g = (N4[:, :, 0] * ch.lam) @ e
    quad = np.trapezoid(g * t4, np.log(t4))
    report("energy 0.1 s..t_end: exact vs quadrature of f on the grid", abs(quad / exact - 1), 5e-3)
    return ch


def main(root: Path) -> int:
    decay_dir = root / "ENDF-B-VIII.0_decay"
    check_two_member(decay_dir)
    lib = load_library(decay_dir)
    ys = [y for y in read_yields(root / "ENDF-B-VIII.0_nfy" / "nfy-092_U_235.endf") if y.energy == 0.0253][0].values
    ch = check_full_chain(lib, ys)
    y0, _ = initial_vector(ch, lib, ys)
    _ = total_energy(ch, y0)
    print("ALL PASS" if all(RESULTS) else "SOME CHECKS FAILED")
    return 0 if all(RESULTS) else 1


if __name__ == "__main__":
    sys.exit(main(Path(sys.argv[1])))

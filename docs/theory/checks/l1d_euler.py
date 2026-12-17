"""L1-D checks, part 3: positivity of density and pressure on near-vacuum Euler data.

Ideal gas, gamma = 1.4, periodic [0,1): rho = 1, p = 0.4, u = -u0 for x < 1/2 and +u0 for
x > 1/2.  At x = 1/2 two rarefactions open a near-vacuum region (u0 = 2: Einfeldt's 1-2-3
problem; a vacuum forms for u0 >= 2c/(gamma-1) = 3.74); at x = 0 = 1 the streams collide
(two strong shocks).  K = 30 elements, N = 3.

(a) all-FV slabs (the fallback alone) at CFL 1, 10, 100: rho > 0, p > 0, and the two
    inequalities behind Prop. 5.1/5.2 of the note are verified row by row on the converged
    solution (M-matrix form of the mass equation; superadditivity inequality for rho*e).
(b) hybrid DG / subcell-FV march: every accepted DG element carries the certificates
    rho > 0 and rho*E - m^2/2 > 0 on the whole space-time element; FV elements have positive
    subcell states; mass, momentum and energy are conserved to round-off.

Run: OMP_NUM_THREADS=1 python3 l1d_euler.py     (~4 min)
"""
import numpy as np
from l1d_common import (check, finish, Euler, Slab, Detector, march, project_initial,
                        cheb_product_2d, min_enclosure, solve_continuation)

g = 1.4
K, N = 30, 3
dx = 1.0 / K
ph = Euler(g)


def data(u0):
    E0 = 0.4 / (g - 1) + 0.5 * u0 * u0
    return lambda x: np.stack([np.ones_like(x), np.where(x < 0.5, -u0, u0), E0 * np.ones_like(x)])


def fv_inequalities(s, W, W0, nu):
    """Row-wise check of the mass M-matrix structure and of the rho*e inequality for the
    all-FV slab.  W[c, e, b, a]; returns (min rho, min p, min diag dominance margin,
    min of lhs - rhs of the energy inequality scaled by rho*e)."""
    n = s.N + 1
    worst_e = np.inf
    prev = W0.reshape(3, K * n)
    for b in range(n):
        U = W[:, :, b, :].reshape(3, K * n)
        hx = np.tile(s.h, K)
        nus = nu * s.h[b] / hx                       # nu_{b,a} per subcell
        u, p = ph.prim(U)
        w = p / (g - 1)
        Ur = np.roll(U, -1, axis=1)
        lam_r = np.maximum(ph.speed(U), ph.speed(Ur))    # face i+1/2
        lam_l = np.roll(lam_r, 1)                        # face i-1/2
        d = 1 + 0.5 * nus * (lam_r + lam_l)
        up, pp, rp, wp = (np.roll(a, -1) for a in (u, p, U[0], w))       # neighbour i+1
        um, pm, rm, wm = (np.roll(a, 1) for a in (u, p, U[0], w))        # neighbour i-1
        km = (lam_r - up) - (g - 1) * pp / (2 * rp * (lam_r - up))
        kp = (lam_l + um) - (g - 1) * pm / (2 * rm * (lam_l + um))
        wprev = (g - 1) * 0 + (prev[2] - 0.5 * prev[1] ** 2 / prev[0])
        gap = d * w - wprev - 0.5 * nus * (km * wp + kp * wm)
        worst_e = min(worst_e, (gap / w).min())
        # mass rows: d rho_i - nus/2 (lam_r - u_{i+1}) rho_{i+1} - nus/2 (lam_l + u_{i-1}) rho_{i-1} = rho_prev
        mass_res = d * U[0] - 0.5 * nus * ((lam_r - up) * rp + (lam_l + um) * rm) - prev[0]
        assert np.abs(mass_res).max() < 1e-8 * max(1.0, np.abs(d * U[0]).max()), np.abs(mass_res).max()
        assert (lam_r - up).min() > 0 and (lam_l + um).min() > 0 and km.min() > 0 and kp.min() > 0
        prev = U
    u, p = ph.prim(W)
    return W[0].min(), p.min(), worst_e


print("(a) all-FV slabs, one slab from the discontinuous data")
for u0, cfl in ((2.0, 1.0), (2.0, 10.0), (2.0, 100.0), (5.0, 1.0), (5.0, 10.0), (5.0, 100.0)):
    s = Slab(ph, N, K, dx)
    un = project_initial(s, data(u0))
    dt = cfl * dx / (u0 + np.sqrt(g * 0.4))
    m0 = s.mass(un)
    allfv = np.ones(K, dtype=bool)
    u, ok, hist = s.solve(un, allfv, dt, maxit=80)
    how = f"direct Newton, {len(hist) - 1} it."
    if not ok:
        u, ok, nit, steps = solve_continuation(s, un, allfv, dt, maxit=80)
        how = (f"direct Newton stagnated at |R| = {hist[-1]:.1e}; dt-continuation "
               f"({steps} steps, {nit} it.)")
    W = s.to_subcells(u)
    W0 = np.einsum("aj,cej->cea", s.A, un)
    rmin, pmin, we = fv_inequalities(s, W, W0, dt / dx)
    drift = np.abs(s.mass(s.end_trace(u)) - m0).max()
    check(f"u0={u0:g}, CFL {cfl:g}: converged, rho > 0, p > 0, M-matrix rows, "
          "energy inequality, conservation",
          ok and rmin > 0 and pmin > 0 and we >= -1e-9 and drift < 1e-12,
          f"min rho {rmin:.2e}, min p {pmin:.2e}, min (lhs-rhs)/(rho e) {we:.1e}, "
          f"drift {drift:.1e}; {how}")

print("(b) hybrid DG / subcell FV march to T = 0.1")
pos = [lambda c: c[0], lambda c: cheb_product_2d(c[0], c[2]) - 0.5 * cheb_product_2d(c[1], c[1])]
for u0, cfl in ((2.0, 1.0), (3.5, 1.0), (5.0, 3.0)):
    s = Slab(ph, N, K, dx)
    un = project_initial(s, data(u0))
    det = Detector(s, [0, 1, 2], positive=pos)
    m0 = s.mass(un)
    tr = dict(rmin=np.inf, pmin=np.inf, drift=0.0, cert=True, nflag=0, nel=0)

    def log(t, un_, flags, outer):
        Wn = np.einsum("aj,cej->cea", s.A, un_)
        u_, p_ = ph.prim(Wn[:, flags])
        if flags.any():
            tr["rmin"] = min(tr["rmin"], Wn[0][flags].min())
            tr["pmin"] = min(tr["pmin"], p_.min())
        for e in np.nonzero(~flags)[0]:           # slab-end trace of accepted DG elements
            for fn in pos:
                c = fn(un_[:, e, None, :])
                tr["cert"] &= min_enclosure(c, 0.0, threshold=0.0)[0] > 0
        tr["drift"] = max(tr["drift"], np.abs(s.mass(un_) - m0).max())
        tr["nflag"] += flags.sum()
        tr["nel"] += K

    T = 0.1
    nsteps = int(np.ceil(T * (u0 + np.sqrt(g * 0.4)) / (cfl * dx)))
    un, st = march(s, det, un, T, T / nsteps, log=log)
    check(f"u0={u0:g}, CFL {cfl:g}: positivity (FV subcells and certified DG elements), conservation",
          tr["rmin"] > 0 and tr["pmin"] > 0 and tr["cert"] and tr["drift"] < 1e-12,
          f"min FV rho {tr['rmin']:.2e}, min FV p {tr['pmin']:.2e}, drift {tr['drift']:.1e}, "
          f"{st['solves']} solves / {st['slabs']} slabs (max {st['max_outer']}), "
          f"FV {100 * tr['nflag'] / tr['nel']:.0f}%, PAD flags {st['reasons']['pad']}, "
          f"rough {st['reasons']['dmp']}, candidates rejected for solver failure {st['newton_fail']}")
finish()

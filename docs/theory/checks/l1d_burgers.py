"""L1-D checks, part 2: Burgers through a shock with the a-posteriori subcell fallback.

u_t + (u^2/2)_x = 0 on [0,1) periodic, u0 = 0.5 + sin(2 pi x): shock forms at t = 1/(2 pi) = 0.159
and travels with speed 1/2; T = 0.4.  K = 30 elements, implicit space-time slabs.

Run: OMP_NUM_THREADS=1 python3 l1d_burgers.py     (~3 min)
"""
import numpy as np
from numpy.polynomial import chebyshev as C
from l1d_common import (check, finish, Burgers, Slab, Detector, march, project_initial,
                        range_enclosure, int_T, scale_to_bounds)

K, T = 30, 0.4
dx = 1.0 / K
u0 = lambda x: 0.5 + np.sin(2 * np.pi * x)


def exact(x, t):
    xp = (x - 0.5 * t) % 1.0
    lo = np.where(xp < 0.5, 0.0, -1.0)
    hi = np.where(xp < 0.5, 1.0, 0.0)
    for _ in range(70):
        mid = 0.5 * (lo + hi)
        g = mid - np.sin(2 * np.pi * (xp - mid * t))
        hi = np.where(g > 0, mid, hi)
        lo = np.where(g > 0, lo, mid)
    return 0.5 + 0.5 * (lo + hi)


def l1_error(un):
    xs = -1 + (2 * np.arange(200) + 1) / 200
    return sum(np.mean(np.abs(C.chebval(xs, un[0, e]) - exact((e + 0.5 * (1 + xs)) * dx, T))) * dx
               for e in range(K))


def final_range(slab, un, enc):
    lo, hi = np.inf, -np.inf
    for e in range(K):
        if enc[e]:
            w = slab.A @ un[0, e]
            lo, hi = min(lo, w.min()), max(hi, w.max())
        else:
            a, _, _, b = range_enclosure(un[0, e], 1e-12)
            lo, hi = min(lo, a), max(hi, b)
    return lo, hi


def run(N, cfl, sticky=True, mode="hybrid"):
    s = Slab(Burgers, N, K, dx)
    un = project_initial(s, u0)
    det = Detector(s, [0])
    m0 = s.mass(un)[0]
    nsteps = int(np.ceil(T * 1.5 / (cfl * dx)))
    track = dict(drift=0.0, enc=None, lo=np.inf, hi=-np.inf)

    def log(t, un_, flags, outer):
        track["drift"] = max(track["drift"], abs(s.mass(un_)[0] - m0))
        track["enc"] = flags.copy()
        a, b = final_range(s, un_, flags)
        track["lo"], track["hi"] = min(track["lo"], a), max(track["hi"], b)

    flags_fixed = mode == "fv"
    if mode == "hybrid":
        un, st = march(s, det, un, T, T / nsteps, sticky=sticky, log=log)
    else:                                  # all-FV or unlimited DG: fixed flags, no detection
        flags = np.full(K, flags_fixed)
        st = dict(slabs=0, solves=0, newton=0, failed_at=None, mean_out=0, scaled=0)
        dt = T / nsteps
        enc = np.zeros(K, dtype=bool)
        for n in range(nsteps):
            rng = det.data_range(un, enc)
            u, ok, hist = s.solve(un, flags, dt)
            st["solves"] += 1
            st["newton"] += len(hist) - 1
            if not ok:
                st["failed_at"] = n * dt
                break
            tr = s.end_trace(u)
            if mode in ("dg", "scale"):    # are the slab-end element MEANS inside the data range?
                r = det.radius(un, u, dt / dx)
                mean = 0.5 * tr[0] @ int_T(N)
                res = np.abs(s.residual(u, un, flags, dt / dx)).max()
                for e in range(K):
                    idx = np.arange(e - r, e + r + 1) % K
                    m, M = rng[0, idx, 0].min(), rng[0, idx, 1].max()
                    if mean[e] < m - res or mean[e] > M + res:
                        st["mean_out"] += 1
                    elif mode == "scale":  # option (c): scale the slab-end trace into [m, M]
                        tr[0, e], th = scale_to_bounds(tr[0, e], min(m, mean[e]), max(M, mean[e]))
                        st["scaled"] += th < 1.0
            un = tr
            enc = flags.copy()
            st["slabs"] += 1
            log((n + 1) * dt, un, flags, 1)
    return dict(st=st, l1=l1_error(un), drift=track["drift"], lo=track["lo"], hi=track["hi"])


print("Burgers shock, K = 30, T = 0.4; data range [-0.5, 1.5]")
for N in (3, 4, 5, 6):
    r = run(N, 1.0)
    st = r["st"]
    check(f"N={N}, CFL 1: bounded, conservative, shock detected",
          r["lo"] >= -0.5 - 1e-2 and r["hi"] <= 1.5 + 1e-2 and r["drift"] <= 1e-13
          and st["troubled_frac"] > 0,
          f"range over all slabs [{r['lo']:.4f}, {r['hi']:.4f}], mass drift {r['drift']:.1e}, "
          f"L1 {r['l1']:.2e}, {st['solves']} solves / {st['slabs']} slabs (max {st['max_outer']}), "
          f"FV {100 * st['troubled_frac']:.1f}%, rough {st['reasons']['dmp']}, "
          f"smooth-accepted {st['reasons']['dmp_smooth']}, released {st['released']}, "
          f"candidates rejected for solver failure {st['newton_fail']}")

r = run(3, 4.0)
st = r["st"]
check("N=3, CFL 4 (stencil radius ceil(CFL)): bounded, conservative",
      r["lo"] >= -0.5 - 1e-2 and r["hi"] <= 1.5 + 1e-2 and r["drift"] <= 1e-13,
      f"range [{r['lo']:.4f}, {r['hi']:.4f}], drift {r['drift']:.1e}, L1 {r['l1']:.2e}, "
      f"{st['solves']} solves / {st['slabs']} slabs, FV {100 * st['troubled_frac']:.1f}%")

rs = run(3, 1.0, sticky=True)
rf = run(3, 1.0, sticky=False)
check("sticky flags need fewer re-solves than starting every slab unflagged",
      rs["st"]["solves"] < rf["st"]["solves"],
      f"sticky {rs['st']['solves']} solves ({rs['st']['newton']} Newton it.), "
      f"fresh {rf['st']['solves']} ({rf['st']['newton']}), L1 {rs['l1']:.2e} / {rf['l1']:.2e}")

rv = run(3, 1.0, mode="fv")
check("hybrid is more accurate than the all-FV fallback alone (same subcell grid)",
      rs["l1"] < rv["l1"], f"L1 hybrid {rs['l1']:.2e}, all-FV {rv['l1']:.2e}")
check("all-FV slab: discrete maximum principle exactly, conservation to round-off",
      rv["lo"] >= -0.5 - 1e-12 and rv["hi"] <= 1.5 + 1e-12 and rv["drift"] <= 1e-13,
      f"range [{rv['lo']:.6f}, {rv['hi']:.6f}], drift {rv['drift']:.1e}")

# option (c) alone: unlimited DG candidate, and DG + mean-preserving scaling of the slab-end
# trace into the data range of the domain of dependence (certified bounds).
rd = run(3, 1.0, mode="dg")
rd4 = run(3, 4.0, mode="dg")
check("unlimited implicit DG: large over/undershoots; Newton fails at CFL 4",
      (rd["hi"] > 1.5 + 0.1 or rd["lo"] < -0.5 - 0.1) and rd4["st"]["failed_at"] is not None,
      f"CFL 1: slab-end range [{rd['lo']:.3f}, {rd['hi']:.3f}], element means out of the data range "
      f"{rd['st']['mean_out']} times, L1 {rd['l1']:.2e}; CFL 4: range [{rd4['lo']:.3f}, {rd4['hi']:.3f}], "
      f"Newton failed in the slab starting at t={rd4['st']['failed_at']:.2f}")
rc = run(3, 1.0, mode="scale")
rc4 = run(3, 4.0, mode="scale")
print(f"       [info] DG + scaling limiter only: CFL 1: range [{rc['lo']:.4f}, {rc['hi']:.4f}], "
      f"drift {rc['drift']:.1e}, L1 {rc['l1']:.2e}, limited {rc['st']['scaled']} element-slabs, "
      f"means out of range {rc['st']['mean_out']}, failed at {rc['st']['failed_at']}; "
      f"CFL 4: range [{rc4['lo']:.4f}, {rc4['hi']:.4f}], L1 {rc4['l1']:.2e}, "
      f"means out {rc4['st']['mean_out']}, failed at {rc4['st']['failed_at']}")
check("DG + scaling limiter only is not robust: an element mean leaves the data range (CFL 1) "
      "and the Newton failure at CFL 4 remains", rc["st"]["mean_out"] > 0
      and rc4["st"]["failed_at"] is not None and rc["drift"] <= 1e-13)
finish()

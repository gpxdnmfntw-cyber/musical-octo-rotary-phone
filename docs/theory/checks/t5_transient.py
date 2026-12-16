"""T5 check: transient convergence.
 (a) Bessel-series solution of the solid cylinder with Robin surface (Carslaw & Jaeger; Bi=1 and Bi=100):
     spatial spectral convergence of the even-parity axis element, and time order 2N_t+1 at slab ends;
 (b) comparison of the plain-map (P) element with the even-parity (E) element on the same problem;
 (c) manufactured multi-layer solution (fuel/gap/clad) with gap conductance and Robin outer surface.
"""
import numpy as np, scipy.special as sp, scipy.optimize as so
from t5_common import *
from t5_model import *


def bessel_roots(Bi, n):
    f = lambda b: b * sp.j1(b) - Bi * sp.j0(b)
    roots, b = [], 1e-6
    grid = np.linspace(1e-6, 4 * n + 20, 40 * n + 400)
    v = f(grid)
    for i in range(len(grid) - 1):
        if v[i] * v[i + 1] < 0:
            roots.append(so.brentq(f, grid[i], grid[i + 1], xtol=1e-15, rtol=1e-15))
        if len(roots) == n:
            break
    return np.array(roots)


def exact_cyl(Bi, r, t, nterm=120):
    b = bessel_roots(Bi, nterm)
    Cn = 2 * sp.j1(b) / (b * (sp.j0(b) ** 2 + sp.j1(b) ** 2))
    return (Cn[None, :] * sp.j0(np.outer(r, b)) * np.exp(-b[None, :] ** 2 * t)).sum(1)


def run_cyl(Bi, N, Nt, nslab, t0=0.02, t1=0.2, form="E"):
    R = 1.0
    layers = [dict(r0=0.0, r1=R, nel=1, N=N, k=1.0, rhoc=1.0, q=None)]
    m = Model(layers, [], h_out=Bi, Tf_out=lambda t: 0.0)
    u = m.project(lambda r: exact_cyl(Bi, r, t0))
    dt = (t1 - t0) / nslab
    for s in range(nslab):
        u, _ = slab_step(m, u, t0 + s * dt, dt, Nt)
    rr = np.linspace(0, R, 41)
    return np.abs(m.evaluate(u, rr) - exact_cyl(Bi, rr, t1)).max()


def main():
    # sanity of series: initial condition
    r = np.linspace(0, 1, 11)
    check("Bessel series reproduces T=1 at t=0 (Bi=1, 400 terms, interior pts)", abs(exact_cyl(1.0, r[:-1], 0.0, 400) - 1).max() < 5e-3,
          "%.1e" % abs(exact_cyl(1.0, r[:-1], 0.0, 400) - 1).max())
    # (a) spatial convergence, time error negligible
    for Bi in (1.0, 100.0):
        errs = [run_cyl(Bi, N, 8, 4) for N in (3, 5, 7, 9, 11)]
        print("Bi=%g  spatial error vs N (E element):" % Bi, ["%.1e" % e for e in errs])
        check("Bi=%g spatial spectral convergence (err<1e-8 at N=11, monotone)" % Bi,
              errs[-1] < 1e-8 and all(errs[i + 1] < errs[i] for i in range(3)))
    # time order at ends of slabs
    for Nt in (1, 2, 3):
        e1 = run_cyl(1.0, 12, Nt, 2)
        e2 = run_cyl(1.0, 12, Nt, 4)
        p = np.log2(e1 / e2)
        print("Nt=%d: err(2 slabs)=%.2e err(4 slabs)=%.2e order %.2f (expect %d)" % (Nt, e1, e2, p, 2 * Nt + 1))
        check("time order >= 2Nt+1-0.6 for Nt=%d" % Nt, p > 2 * Nt + 1 - 0.6)
    # (b) mesh with two elements (h-refinement, E axis element + r-form element) vs single
    layers = [dict(r0=0.0, r1=1.0, nel=2, N=8, k=1.0, rhoc=1.0, q=None)]
    m = Model(layers, [], h_out=1.0)
    u = m.project(lambda r: exact_cyl(1.0, r, 0.02))
    for s in range(4):
        u, _ = slab_step(m, u, 0.02 + s * 0.045, 0.045, 8)
    rr = np.linspace(0, 1, 41)
    e2el = np.abs(m.evaluate(u, rr) - exact_cyl(1.0, rr, 0.2)).max()
    check("two-element (E axis + r-form element, SIP face) matches series < 1e-8", e2el < 1e-8, "%.1e" % e2el)

    # (c) manufactured multilayer solution with gap conductance
    kL, kR, rcL, rcR, Rf, Rci, Rco, H, hout = 3.0, 1.5, 2.0, 1.2, 0.5, 0.52, 0.6, 7.0, 4.0
    kap, dd, g = 3.0, 0.4, 1.5
    SL = lambda r: np.cos(kap * r)
    SLr = lambda r: -kap * np.sin(kap * r)
    PhiL = kL * Rf * SLr(Rf)                       # r k S_r at the fuel surface
    cc = PhiL / (Rci * kR) - dd * g * np.exp(g * Rci)  # flux continuity
    SR = lambda r: bb + cc * r + dd * np.exp(g * r)
    SRr = lambda r: cc + dd * g * np.exp(g * r)
    bb = SL(Rf) + PhiL / H - cc * Rci - dd * np.exp(g * Rci)  # gap law Phi=-H(T_L-T_R)
    f = lambda t: 1 + 0.5 * np.sin(3 * t)
    fp = lambda t: 1.5 * np.cos(3 * t)
    qL = lambda r, t: rcL * fp(t) * SL(r) + kL * f(t) * (kap ** 2 * np.cos(kap * r) + kap * np.sin(kap * r) / r)
    qR = lambda r, t: rcR * fp(t) * SR(r) - kR * f(t) * (dd * g * g * np.exp(g * r) + SRr(r) / r)
    Tf = lambda t: f(t) * (SR(Rco) + kR * SRr(Rco) / hout)
    # check interface relations
    PhiR = Rci * kR * SRr(Rci)
    check("MMS interface: flux continuity and gap law", abs(PhiR - PhiL) < 1e-13 and abs(PhiL + H * (SL(Rf) - SR(Rci))) < 1e-13)
    out = []
    for (N, nel) in [(3, 1), (5, 1), (7, 1), (9, 1), (11, 1)]:
        layers = [dict(r0=0.0, r1=Rf, nel=nel, N=N, k=kL, rhoc=rcL, q=qL), dict(r0=Rci, r1=Rco, nel=nel, N=N, k=kR, rhoc=rcR, q=qR)]
        m = Model(layers, [("gap", H)], h_out=hout, Tf_out=Tf)
        u = m.project(lambda r: np.where(r <= Rf, SL(r), SR(r)) * f(0.0))
        t, dt = 0.0, 0.1
        for s in range(5):
            u, _ = slab_step(m, u, t, dt, 8)
            t += dt
        rr = np.concatenate([np.linspace(0, Rf, 15), np.linspace(Rci, Rco, 15)])
        ex = np.where(rr <= Rf, SL(rr), SR(rr)) * f(t)
        out.append(np.abs(m.evaluate(u, rr) - ex).max())
    print("MMS multilayer error vs N:", ["%.1e" % e for e in out])
    check("MMS multilayer with gap conductance converges (err < 1e-9 at N=11)", out[-1] < 1e-9 and out[-1] < out[0])
    finish()


if __name__ == "__main__":
    main()

"""T6 checks: what a discretisation does at an area jump that sits on a face with flow (Section 2.3).

A first-order finite-volume scheme with the path-conservative fluctuations of the pipe kernel
(include/stdg/euler/fluctuation.hpp, transcribed here for a perfect gas): path linear in (rho, u, p, A),
N = (0, -(p_L+p_R)/2 * dA, 0), Roe-type dissipation in primitive variables at the path midpoint with
Harten's fix (width 0.1 c) on the acoustic fields, optional low-Mach scaling z = min(1, max(M_L, M_R)) of
the velocity jump, or the Rusanov option.  Steady states are computed by explicit pseudo-time marching
followed by Newton on the steady residual, so that the reported numbers are converged steady states.

 J9   one area jump on a face, subsonic flow: the loss coefficient K = (p0_1 - p0_2)/(rho u_1^2/2) of the
      discrete steady state is positive also for a contraction (the centred jump relation alone gives
      K = (1-r)^3/(1+r) < 0 there), it does not depend on the mesh, and it is set by the dissipation
      operator: O(1) with the low-Mach scaling, proportional to 1/M with z = 1, different again for Rusanov
 J10  a smooth area change sampled cell-wise (every face carries a jump O(h)): K -> 0 at first order

The tolerances are verification tolerances for these statements; none of them is a model constant.
"""
import numpy as np
from t6_common import check, finish

g = 1.4


def fluct(wl, wr, Al, Ar, kind):
    """D^-, D^+ (arrays [3, nfaces]) for primitive traces wl, wr = (rho, u, p) and areas Al, Ar."""
    rl, ul, pl = wl
    rr, ur, pr = wr

    def flux(r, u, p, A):
        return np.array([A * r * u, A * (r * u * u + p), A * u * (g / (g - 1) * p + 0.5 * r * u * u)])
    dA, Am = Ar - Al, 0.5 * (Al + Ar)
    ncp = np.array([0 * rl, -0.5 * (pl + pr) * dA, 0 * rl])
    rho, u = 0.5 * (rl + rr), 0.5 * (ul + ur)
    cl, cr = np.sqrt(g * pl / rl), np.sqrt(g * pr / rr)
    c = 0.5 * (cl + cr)
    drho, du, dp = rr - rl, ur - ul, pr - pl
    if kind == "rusanov":
        s = np.maximum(np.abs(ul) + cl, np.abs(ur) + cr)
        d_r, d_u, d_p = s * drho, s * du, s * dp
    else:
        z = np.minimum(1.0, np.maximum(np.abs(ul) / cl, np.abs(ur) / cr)) if kind == "roe_lm" else 1.0
        c2 = c * c
        a1, a3, a2 = (dp - z * rho * c * du) / (2 * c2), (dp + z * rho * c * du) / (2 * c2), drho - dp / c2
        dl = 0.1 * c

        def fix(lam):
            al = np.abs(lam)
            return np.where(al >= dl, al, (lam * lam + dl * dl) / (2 * dl))
        l1, l2, l3 = fix(u - c), np.abs(u), fix(u + c)
        d_r, d_u, d_p = l1 * a1 + l2 * a2 + l3 * a3, (c / rho) * (l3 * a3 - l1 * a1), c2 * (l1 * a1 + l3 * a3)
    d = np.array([Am * d_r, Am * (u * d_r + rho * d_u), Am * (0.5 * u * u * d_r + rho * u * d_u + d_p / (g - 1))])
    cen = 0.5 * (flux(rr, ur, pr, Ar) - flux(rl, ul, pl, Al) + ncp)
    return cen - 0.5 * d, cen + 0.5 * d


def residual(W, A, dx, pb, kind):
    """steady residual of the cell averages; W = (rho, u, p) [3, n]; stagnation inflow (p0 = rho0 = 1), static outflow"""
    r, u, p = W
    H0 = g / (g - 1)
    hg = H0 - 0.5 * u[0] ** 2
    rg = (hg * (g - 1) / g) ** (1 / (g - 1))                 # inlet ghost: s = s0, H = H0, u extrapolated
    R = np.concatenate([[rg], r, [r[-1]]])
    U = np.concatenate([[u[0]], u, [u[-1]]])
    P = np.concatenate([[rg ** g], p, [pb]])
    Ae = np.concatenate([[A[0]], A, [A[-1]]])
    Dm, Dp = fluct((R[:-1], U[:-1], P[:-1]), (R[1:], U[1:], P[1:]), Ae[:-1], Ae[1:], kind)
    return -(Dp[:, :-1] + Dm[:, 1:]) / dx


def steady(A, pb, kind, nexp=6000):
    n = len(A)
    dx = 1.0 / n
    u0 = np.sqrt(max(2 * g / (g - 1) * (1 - pb ** ((g - 1) / g)), 1e-8)) * A[-1] / A
    W = np.array([np.ones(n), 0.5 * u0, np.full(n, pb)])

    def cons(W):
        r, u, p = W
        return np.array([A * r, A * r * u, A * (p / (g - 1) + 0.5 * r * u * u)])

    def prim(Q):
        r = Q[0] / A
        u = Q[1] / Q[0]
        return np.array([r, u, (g - 1) * (Q[2] / A - 0.5 * r * u * u)])
    Q = cons(W)
    for it in range(nexp):                                   # pseudo-time marching: only a starting guess
        W = prim(Q)
        dt = 0.5 * dx / np.max(np.abs(W[1]) + np.sqrt(g * W[2] / W[0]))
        Q = Q + dt * residual(W, A, dx, pb, kind)
    x = prim(Q).ravel()
    f = lambda x: residual(x.reshape(3, n), A, dx, pb, kind).ravel() * dx
    for it in range(40):                                     # Newton with a difference Jacobian (toy size)
        f0 = f(x)
        if np.max(np.abs(f0)) < 1e-13:
            break
        J = np.empty((3 * n, 3 * n))
        for j in range(3 * n):
            h = 1e-7 * max(1.0, abs(x[j]))
            xp = x.copy()
            xp[j] += h
            J[:, j] = (f(xp) - f0) / h
        x = x - np.linalg.solve(J, f0)
    return x.reshape(3, n), np.max(np.abs(f(x)))


def p0of(r, u, p):
    return p * (1 + 0.5 * (g - 1) * u * u / (g * p / r)) ** (g / (g - 1))


def loss(W, i1, i2):
    r, u, p = W
    K = (p0of(r[i1], u[i1], p[i1]) - p0of(r[i2], u[i2], p[i2])) / (0.5 * r[i1] * u[i1] ** 2)
    ds = (np.log(p[i2] / r[i2] ** g) - np.log(p[i1] / r[i1] ** g)) / (g - 1)
    return K, ds, u[i1] / np.sqrt(g * p[i1] / r[i1])


def jump_case(rr, n, pb, kind):
    A = np.where(np.arange(n) < n // 2, rr, 1.0)             # A_1 = rr upstream, A_2 = 1 downstream
    W, res = steady(A, pb, kind)
    return loss(W, 3, n - 4) + (res,)


if __name__ == "__main__":
    K_lin = lambda r: (1 - r) ** 3 / (1 + r)
    # ------------------------------------------------------------ J9
    tab = {}
    worst = 0.0
    for kind, pb in (("roe_lm", 0.997), ("roe", 0.997), ("rusanov", 0.97)):
        for rr in (0.5, 2.0):
            for n in (40, 80):
                K, ds, M1, res = jump_case(rr, n, pb, kind)
                tab[kind, rr, n] = (K, ds, M1)
                worst = max(worst, res)
    fmt = lambda kind: "; ".join("r=%.1f: K=%+.3f (n=40), %+.3f (n=80), M1=%.4f, ds=%+.1e" % (rr, tab[kind, rr, 40][0], tab[kind, rr, 80][0], tab[kind, rr, 80][2], tab[kind, rr, 80][1]) for rr in (0.5, 2.0))
    check("J9 steady states converged (Newton on the steady residual)", worst < 1e-12, "max residual %.1e" % worst)
    check("J9 low-Mach-scaled Roe: discrete loss is POSITIVE for expansion and contraction (centred relation: %+.3f, %+.3f) and entropy increases"
          % (K_lin(0.5), K_lin(2.0)), all(tab["roe_lm", rr, n][0] > 0.1 and tab["roe_lm", rr, n][1] > 0 for rr in (0.5, 2.0) for n in (40, 80)), fmt("roe_lm"))
    dev = max(abs(tab[k, rr, 40][0] / tab[k, rr, 80][0] - 1) for k in ("roe_lm", "roe", "rusanov") for rr in (0.5, 2.0))
    check("J9 the loss does not depend on the mesh (n = 40 vs 80)", dev < 0.02, "max relative change %.1e" % dev)
    check("J9 Roe with z = 1: loss of many dynamic heads", all(tab["roe", rr, 80][0] > 5 for rr in (0.5, 2.0)), fmt("roe"))
    check("J9 Rusanov: a third value", all(tab["rusanov", rr, 80][0] > 0 for rr in (0.5, 2.0)), fmt("rusanov"))
    # Mach scaling of the loss for z = 1: K*M ~ const (pressure loss ~ rho c u), for roe_lm K ~ const
    scan = {}
    for kind in ("roe", "roe_lm"):
        scan[kind] = [jump_case(0.5, 40, pb, kind)[:3:2] for pb in (0.9995, 0.998, 0.992)]
    KM = [K * M for K, M in scan["roe"]]
    Klm = [K for K, M in scan["roe_lm"]]
    check("J9 expansion r=1/2, Mach scan: K*M is constant for z = 1 (loss ~ rho c u, cf. Prop 2.2); K stays O(1), weakly Mach dependent, with the low-Mach scaling",
          np.ptp(KM) / np.mean(KM) < 0.02 and 0.2 < min(Klm) and max(Klm) < 0.5 and scan["roe"][0][0] / scan["roe"][-1][0] > 2.5,
          "z=1: " + ", ".join("M=%.4f K=%.2f K*M=%.4f" % (M, K, K * M) for K, M in scan["roe"]) + "; low-Mach: " + ", ".join("M=%.4f K=%.3f" % (M, K) for K, M in scan["roe_lm"]))
    # ------------------------------------------------------------ J10
    rows = []
    ok = True
    for rr in (0.5, 2.0):
        Ks = []
        for n in (30, 60, 120):
            x = (np.arange(n) + 0.5) / n
            A = np.interp(x, [0, 1 / 3, 2 / 3, 1], [rr, rr, 1, 1])
            W, res = steady(A, 0.997, "roe_lm")
            Ks.append(loss(W, 1, n - 2)[0])
            ok &= res < 1e-12
        ratios = [Ks[i] / Ks[i + 1] for i in range(2)]
        ok &= all(1.6 < q < 2.4 for q in ratios) and Ks[-1] > 0
        rows.append("r=%.1f: K = %s (n=30,60,120), ratios %s" % (rr, ", ".join("%.4f" % k for k in Ks), ", ".join("%.2f" % q for q in ratios)))
    check("J10 linear area ramp sampled cell-wise, low-Mach-scaled Roe: K -> 0 at first order", ok, "; ".join(rows))
    finish()

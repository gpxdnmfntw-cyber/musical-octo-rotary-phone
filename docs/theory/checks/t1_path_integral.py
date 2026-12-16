"""T1 checks, Section 3.4: closed-form path integral of the non-conservative products, and
conservation with exact polynomial products (Section 6.4).

Verifies:
  Prop 3.8  For the path linear in primitive variables w = (alpha_k, rho_k, u_k, p_k, A) and closures
            P_kl, V_kl linear in w, every non-conservative integrand of the area-averaged n-phase BN
            model (PLAN.md Sec. 2) is a polynomial of degree <= 3 in sigma, so Simpson's rule
            (g(0) + 4 g(1/2) + g(1))/6 is exact.  Compared with mpmath quad (30 digits) on random
            3-phase states.  Counter-checks: linear path in conservative variables, and a rational
            (mass-weighted) closure u_I, are NOT integrated exactly by Simpson; Clenshaw-Curtis in
            sigma converges spectrally for them (fallback).
  Prop 6.8  Burgers with exact products: conservation holds if the flux traces inside the
            fluctuations are integrated with the same (exact) rule as the volume term (H); only the
            dissipative part may be interpolated.  Exact volume + interpolated flux traces is not
            conservative.
  C5/C8     (Sec. 9 row 8) order of operations with exact products: full Newton solves of Burgers
            space-time slabs on discontinuous data (Rusanov, exact flux traces in the fluctuations).
            Pi_N d_xi f (derivative of the UNPROJECTED degree-2N product, Pi_N last) conserves
            sum_i int u_i to round-off; d_xi Pi_N f (project first, then differentiate) does not (N >= 2).
"""
import numpy as np
import mpmath as mp
from t1_common import check, finish, cgl, vander, int_T, gauss, dmat, lift, mass, leg_proj_matrix

mp.mp.dps = 30
rng = np.random.default_rng(17)
n = 3  # phases


def random_state():
    a = rng.random(n) + 0.1
    return {"alpha": a / a.sum(), "rho": rng.random(n) * 900 + 1, "u": rng.standard_normal(n) * 5,
            "p": rng.random(n) * 1e6 + 1e5, "A": rng.random() + 0.5}


# linear closures: P_kl = sum_j a[k,l,j] p_j, V_kl = sum_j b[k,l,j] u_j, u_I = sum_j c_j u_j
acoef = rng.random((n, n, n))
bcoef = rng.random((n, n, n))
ccoef = rng.random(n)
ccoef /= ccoef.sum()


def ncp_integrand(w, dw, closure="linear"):
    """Non-conservative integrand B(psi) dpsi/dsigma for the BN system with primitive path:
    alpha eq:   u_I * dalpha_k
    momentum:  -A sum_l P_kl dalpha_l - alpha_k p_k dA
    energy:    -A sum_l P_kl V_kl dalpha_l"""
    a, p, u, A = w["alpha"], w["p"], w["u"], w["A"]
    if closure == "linear":
        uI = sum(ccoef[j] * u[j] for j in range(n))
    else:   # mass-weighted interface velocity: rational in primitives
        m = [a[j] * w["rho"][j] for j in range(n)]
        uI = sum(m[j] * u[j] for j in range(n)) / sum(m)
    P = [[sum(acoef[k, l, j] * p[j] for j in range(n)) for l in range(n)] for k in range(n)]
    V = [[sum(bcoef[k, l, j] * u[j] for j in range(n)) for l in range(n)] for k in range(n)]
    out = []
    for k in range(n):
        out.append(uI * dw["alpha"][k])
        out.append(-A * sum(P[k][l] * dw["alpha"][l] for l in range(n)) - a[k] * p[k] * dw["A"])
        out.append(-A * sum(P[k][l] * V[k][l] * dw["alpha"][l] for l in range(n)))
    return out


def prim_path(wL, wR, s):
    return {key: (wL[key] + s * (wR[key] - wL[key])) for key in wL}


def diffw(wL, wR):
    return {key: (wR[key] - wL[key]) for key in wL}


def to_mp(w):
    return {k: (mp.matrix(list(v)) if hasattr(v, "__len__") else mp.mpf(v)) for k, v in w.items()}


def mp_path(wL, wR, s, conservative=False):
    if not conservative:
        return {k: wL[k] + s * (wR[k] - wL[k]) if not hasattr(wL[k], "rows") else
                mp.matrix([wL[k][i] + s * (wR[k][i] - wL[k][i]) for i in range(wL[k].rows)]) for k in wL}
    # linear path in conservative variables (A alpha, A alpha rho, A alpha rho u, A): u = m / (alpha rho)
    def cons(w):
        return {"Aa": [w["A"] * w["alpha"][i] for i in range(n)],
                "Ar": [w["A"] * w["alpha"][i] * w["rho"][i] for i in range(n)],
                "Am": [w["A"] * w["alpha"][i] * w["rho"][i] * w["u"][i] for i in range(n)], "A": w["A"]}
    cL, cR = cons(wL), cons(wR)
    c = {k: (cL[k] + s * (cR[k] - cL[k])) if k == "A" else [cL[k][i] + s * (cR[k][i] - cL[k][i]) for i in range(n)]
         for k in cL}
    A = c["A"]
    alpha = [c["Aa"][i] / A for i in range(n)]
    rho = [c["Ar"][i] / c["Aa"][i] for i in range(n)]
    u = [c["Am"][i] / c["Ar"][i] for i in range(n)]
    # pressures: keep linear (EOS-free comparison; the point is the u = m/rho nonlinearity)
    p = [wL["p"][i] + s * (wR["p"][i] - wL["p"][i]) for i in range(n)]
    return {"alpha": alpha, "rho": rho, "u": u, "p": p, "A": A}


def mp_integral(wL, wR, closure="linear", conservative=False):
    res = []
    for comp in range(3 * n):
        def g(s, comp=comp):
            w = mp_path(wL, wR, s, conservative)
            dw = {}
            h = mp.mpf(10) ** -12
            wp, wm = mp_path(wL, wR, s + h, conservative), mp_path(wL, wR, s - h, conservative)
            for key in ("alpha", "A"):
                dw[key] = ([(wp[key][i] - wm[key][i]) / (2 * h) for i in range(n)] if key == "alpha"
                           else (wp[key] - wm[key]) / (2 * h))
            return ncp_integrand(w, dw, closure)[comp]
        res.append(mp.quad(g, [0, 1]))
    return np.array([float(r) for r in res])


def simpson(wL, wR, closure="linear", conservative=False):
    vals = []
    for s in (0.0, 0.5, 1.0):
        if conservative:
            w = mp_path(to_mp(wL), to_mp(wR), mp.mpf(s), True)
            w = {k: (np.array([float(x) for x in v]) if isinstance(v, list) else float(v)) for k, v in w.items()}
            h = 1e-7
            wp = mp_path(to_mp(wL), to_mp(wR), mp.mpf(s + h), True)
            wm = mp_path(to_mp(wL), to_mp(wR), mp.mpf(s - h), True)
            dw = {"alpha": np.array([float((wp["alpha"][i] - wm["alpha"][i]) / (2 * h)) for i in range(n)]),
                  "A": float((wp["A"] - wm["A"]) / (2 * h))}
        else:
            w, dw = prim_path(wL, wR, s), diffw(wL, wR)
        vals.append(np.array(ncp_integrand(w, dw, closure), dtype=float))
    return (vals[0] + 4 * vals[1] + vals[2]) / 6


def cc_sigma(wL, wR, closure, M):
    x = 0.5 * (1 + cgl(M))
    wcc = np.linalg.solve(vander(M).T, int_T(M)) / 2
    vals = [np.array(ncp_integrand(prim_path(wL, wR, s), diffw(wL, wR), closure), dtype=float) for s in x]
    return sum(wk * v for wk, v in zip(wcc, vals))


def mp_state(w):
    return {k: (mp.matrix([mp.mpf(float(x)) for x in v]) if hasattr(v, "__len__") else mp.mpf(float(v)))
            for k, v in w.items()}


def mp_prim_integral(wL, wR, closure):
    """high-precision quadrature along the primitive path (derivatives are the constant differences)."""
    out = []
    dw = diffw(wL, wR)
    for comp in range(3 * n):
        g = lambda s, comp=comp: ncp_integrand(
            {k: (np.array([mp.mpf(float(wL[k][i])) + s * mp.mpf(float(dw[k][i])) for i in range(n)], dtype=object)
                 if hasattr(wL[k], "__len__") else mp.mpf(float(wL[k])) + s * mp.mpf(float(dw[k])))
             for k in wL}, dw, closure)[comp]
        out.append(float(mp.quad(g, [0, 1])))
    return np.array(out)


print("== Prop 3.8: Simpson == exact for the primitive-linear path, linear closures")
worst = 0.0
for trial in range(20):
    wL, wR = random_state(), random_state()
    ref = mp_prim_integral(wL, wR, "linear")
    sim = simpson(wL, wR, "linear")
    worst = max(worst, np.max(np.abs(sim - ref) / (np.abs(ref) + 1e-300 + np.abs(ref).max() * 1e-16)))
check(f"3-phase BN, 20 random state pairs: Simpson closed form == 30-digit quadrature (max rel err {worst:.1e})",
      worst < 1e-12)

print("== counter-checks")
wL, wR = random_state(), random_state()
ref = mp_prim_integral(wL, wR, "massweighted")
sim = simpson(wL, wR, "massweighted")
ia = [3 * k for k in range(n)]                      # volume-fraction equations: u_I * dalpha_k
err_s = np.max(np.abs(sim[ia] - ref[ia])) / np.max(np.abs(ref[ia]))
check(f"rational (mass-weighted) u_I: Simpson NOT exact in the alpha equations (rel err {err_s:.1e})", err_s > 1e-8)
errs = [np.max(np.abs(cc_sigma(wL, wR, "massweighted", M) - ref)) / np.max(np.abs(ref)) for M in (4, 8, 16, 32)]
print("   Clenshaw-Curtis in sigma, M = 4, 8, 16, 32:", [f"{e:.1e}" for e in errs])
check("Clenshaw-Curtis fallback converges (M=32 error < 1e-10 relative)", errs[-1] < 1e-10)
# conservative-variable linear path: u = m / rho is rational in sigma
wL, wR = random_state(), random_state()
wR["rho"] = wL["rho"] * (1 + 3 * rng.random(n))
refc = mp_integral(mp_state(wL), mp_state(wR), "linear", conservative=True)
simc = simpson(wL, wR, "linear", conservative=True)
err_c = np.max(np.abs(simc - refc)) / np.max(np.abs(refc))
check(f"linear path in conservative variables: integrand non-polynomial, Simpson NOT exact (rel err {err_c:.1e})",
      err_c > 1e-8)

# ------------------------------------------------------------------ Prop 6.8
print("== Prop 6.8: exact products (Burgers) - consistent treatment of flux traces in fluctuations")
f = lambda u: 0.5 * u * u
for N in (2, 3, 5):
    K = 6
    V = vander(N)
    wcc = np.linalg.solve(V.T, int_T(N))
    gx, gw = gauss(3 * N + 3)
    Tg = np.polynomial.chebyshev.chebvander(gx, N)
    U = rng.standard_normal((K, N + 1, N + 1))     # [tau][xi]
    one, alt = np.ones(N + 1), (-1.0) ** np.arange(N + 1)
    trR = [U[i] @ one for i in range(K)]            # tau-coefficients of u_i(+1, tau)
    trL = [U[i] @ alt for i in range(K)]
    exact = lambda c: gw @ f(Tg @ c)                # int f(trace) dtau, exact
    nodal = lambda c: V @ c
    CC = lambda vals: wcc @ vals
    tot = {"A": 0.0, "B": 0.0, "C": 0.0}
    for i in range(K):
        j = (i + 1) % K
        qL, qR = nodal(trR[i]), nodal(trL[j])        # face i+1/2 at CGL tau nodes
        s = np.maximum(np.abs(qL), np.abs(qR))
        dis = 0.5 * s * (qR - qL)
        # contributions to sum of element means: element i gets vol(+1) + D^-, element j gets -vol(-1) + D^+
        # (A) everything collocated
        tot["A"] += CC(f(qL)) + CC(0.5 * (f(qR) - f(qL)) - dis) - CC(f(qR)) + CC(0.5 * (f(qR) - f(qL)) + dis)
        # (B) exact volume, fully interpolated fluctuation
        tot["B"] += exact(trR[i]) + CC(0.5 * (f(qR) - f(qL)) - dis) - exact(trL[j]) + CC(0.5 * (f(qR) - f(qL)) + dis)
        # (C) exact volume, exact flux traces in the fluctuation, interpolated dissipation
        cen = 0.5 * (exact(trL[j]) - exact(trR[i]))
        tot["C"] += exact(trR[i]) + (cen - CC(dis)) - exact(trL[j]) + (cen + CC(dis))
    check(f"N={N}: collocated everywhere: flux sum {tot['A']:.1e} == 0", abs(tot["A"]) < 1e-12)
    check(f"N={N}: exact volume + interpolated fluctuation: flux sum {tot['B']:.2e} != 0 (conservation lost)",
          abs(tot["B"]) > 1e-6)
    check(f"N={N}: exact volume + exact flux traces, interpolated dissipation: flux sum {tot['C']:.1e} == 0",
          abs(tot["C"]) < 1e-12)
# ------------------------------------------------------------------ C5/C8: order of operations
print("== C5/C8 (Sec. 9 row 8): exact products, Burgers slabs on discontinuous data, Newton solves")


class ExactBurgers:
    """Scalar Burgers space-time slab, periodic, exact products (degree 2N per variable), Rusanov.
    order = 'diff_then_project': vol = Pi_N d_xi f   (contract C5/C8)
    order = 'project_then_diff': vol = d_xi Pi_N f   (cheap reading; violates (H))
    order = 'project_then_diff_ptraces': vol = d_xi Pi_N f and the flux traces in the fluctuations are the
            traces of Pi_N f (satisfies (H) with P f := Pi_N f, hence conservative; not consistent, since
            the face flux is no longer f(trace)) -- counterexample to "(3.4) only if exact traces" (Prop 6.8)
    Flux traces inside the fluctuations (first two orders): exact f(trace), projected Pi_N^tau;
    dissipation at CGL tau nodes."""

    def __init__(self, N, ds, dt, order):
        self.N, self.ds, self.order = N, np.asarray(ds), order
        self.K = len(ds)
        self.nu = dt / self.ds
        n1, N2 = N + 1, 2 * N
        self.D, self.D2 = dmat(N), dmat(N2)
        self.P = leg_proj_matrix(N2, N)                    # Pi_N : P_2N -> P_N (unweighted L^2)
        self.V, self.W = vander(N), np.linalg.inv(vander(N))
        self.V2N = np.polynomial.chebyshev.chebvander(cgl(N2), N)   # P_N coeffs -> values on 2N grid
        self.W2 = np.linalg.inv(vander(N2))
        self.lp, self.lm = lift(N, 1), lift(N, -1)
        self.one, self.alt = np.ones(n1), (-1.0) ** np.arange(n1)
        self.f = lambda u: 0.5 * u * u

    def prod(self, c):          # exact Chebyshev coefficients (degree 2N) of f(p), p in P_N (1D)
        return self.W2 @ self.f(self.V2N @ c)

    def residual(self, x, prev):
        K, N = self.K, self.N
        U = x.reshape(K, N + 1, N + 1)                     # [elem][tau][xi]
        trR = U @ self.one                                 # u_i(+1, tau), tau-coefficients
        trL = U @ self.alt                                 # u_i(-1, tau)
        Dm, Dp = np.empty((K, N + 1)), np.empty((K, N + 1))   # D^-_{i+1/2}, D^+_{i+1/2}
        F2s = [self.W2 @ self.f(self.V2N @ U[i] @ self.V2N.T) @ self.W2.T for i in range(K)]  # exact, [tau][xi]
        Fps = [self.P @ F2 @ self.P.T for F2 in F2s]                                       # Pi_N f
        for i in range(K):
            a, b = trR[i], trL[(i + 1) % K]
            av, bv = self.V @ a, self.V @ b
            dis = self.W @ (np.maximum(np.abs(av), np.abs(bv)) * (bv - av))
            if self.order == "project_then_diff_ptraces":
                cen = Fps[(i + 1) % K] @ self.alt - Fps[i] @ self.one   # traces of Pi_N f
            else:
                cen = self.P @ (self.prod(b) - self.prod(a))   # exact flux difference, projected in tau
            Dm[i], Dp[i] = 0.5 * cen - 0.5 * dis, 0.5 * cen + 0.5 * dis
        R = np.empty_like(U)
        for i in range(K):
            if self.order == "diff_then_project":
                vol = self.P @ (F2s[i] @ self.D2.T) @ self.P.T
            else:
                vol = Fps[i] @ self.D.T
            R[i] = (self.D @ U[i] + np.outer(self.lm, self.alt @ U[i] - prev[i])
                    + self.nu[i] * (vol + np.outer(Dm[i], self.lp) + np.outer(Dp[(i - 1) % K], self.lm)))
        return R.ravel()

    def solve(self, prev):
        K, N = self.K, self.N
        U = np.zeros((K, N + 1, N + 1))
        U[:, 0, :] = prev
        x = U.ravel()
        for it in range(40):
            r = self.residual(x, prev)
            if np.abs(r).max() < 1e-13:
                break
            J = np.empty((x.size, x.size))
            h = 1e-7
            for j in range(x.size):
                xp, xm = x.copy(), x.copy()
                xp[j] += h
                xm[j] -= h
                J[:, j] = (self.residual(xp, prev) - self.residual(xm, prev)) / (2 * h)
            x = x - np.linalg.solve(J, r)
        r = self.residual(x, prev)
        return x.reshape(K, N + 1, N + 1), r

    def mass(self, prev):
        return sum(self.ds[i] / 2 * int_T(self.N) @ prev[i] for i in range(self.K))


def project_cell(g, N, a, b):
    gx2, gw2 = gauss(N + 30)
    s = a + (b - a) * (gx2 + 1) / 2
    return np.linalg.solve(mass(N), vander(N, gx2).T @ (gw2 * g(s)))


u0_rough = lambda s: np.where(s < 0.5, 2.0, -1.0) + 0.3 * np.sin(6 * np.pi * s)
K = 6
rng_m = np.random.default_rng(3)
ds = 1 + 0.3 * rng_m.uniform(-1, 1, K)
ds /= ds.sum()
edges = np.concatenate([[0.0], np.cumsum(ds)])
dt = 0.04                                   # max|u| ~ 2.3: wave CFL ~ 0.4..0.7 on the non-uniform mesh
b1 = {}
for N in (1, 2, 3):
    for order in ("diff_then_project", "project_then_diff", "project_then_diff_ptraces"):
        S = ExactBurgers(N, ds, dt, order)
        prev = np.array([project_cell(u0_rough, N, edges[i], edges[i + 1]) for i in range(K)])
        m0 = S.mass(prev)
        worst_res, worst_rmean = 0.0, 0.0
        for slab in range(2):
            U, r = S.solve(prev)
            Rm = r.reshape(K, N + 1, N + 1)
            rmean = abs(sum(ds[i] / 2 * int_T(N) @ Rm[i] @ int_T(N) for i in range(K)))
            worst_res, worst_rmean = max(worst_res, np.abs(r).max()), max(worst_rmean, rmean)
            prev = U.transpose(0, 2, 1) @ S.one     # trace at tau = +1: sum_k U[i,k,:]
        b1[(N, order)] = (abs(S.mass(prev) - m0), worst_res, worst_rmean)
        print(f"   N={N} {order:25s}: |mass change| over 2 slabs {b1[(N, order)][0]:.1e} "
              f"(Newton residual {worst_res:.1e}, residual mean {worst_rmean:.1e})")
for N in (1, 2, 3):
    md, res, rm = b1[(N, "diff_then_project")]
    check(f"N={N}: Pi_N d_xi f (contract order), discontinuous data: mass conserved ({md:.1e}, "
          f"Newton residual {res:.1e})", md < 1e-13 and res < 1e-12)
for N in (2, 3):
    md, res, rm = b1[(N, "project_then_diff")]
    check(f"N={N}: d_xi Pi_N f (project first) with exact flux traces: conservation lost ({md:.1e} >> "
          f"residual mean {rm:.1e}) -- fourth failure mode of (H)", md > 1e-6 and res < 1e-12)
for N in (2, 3):
    md, res, rm = b1[(N, "project_then_diff_ptraces")]
    check(f"N={N}: d_xi Pi_N f with the traces of Pi_N f in the fluctuations: conservative ({md:.1e}) "
          f"-- (H) is sufficient, exactness of the traces is not necessary (Prop 6.8)", md < 1e-13 and res < 1e-12)
md, _, _ = b1[(1, "project_then_diff")]
check(f"N=1: project-first still conservative (deg f = 2 and P_2(1) = P_2(-1), so the trace difference "
      f"of Pi_1 f equals that of f): mass change {md:.1e}", md < 1e-13)
finish()

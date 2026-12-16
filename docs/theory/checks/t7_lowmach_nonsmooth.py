"""T7 checks, Section 8: low-Mach conditioning/scaling and non-smooth branches.

  Rem 8.1 (numerical)  quasi-1D Euler slab Jacobian in dimensional conservative variables (rho0 = 1e3,
        c0 = 1.5e3, i.e. q ~ (1e3, 1e3 M c0, 1e9)): 2-norm condition number of the element block and backward
        error of the block-Thomas line solve, without and with the diagonal scaling D = diag(rho0, rho0 c0,
        rho0 c0^2) (KINSOL uscale = fscale = D^-1; J_scaled = D^-1 J D). Reported, not gated (D16).
        Condition number of the eigenvector matrix R of the frozen flux Jacobian (needed by KFD) in
        conservative variables vs Mach, raw and scaled.
  Rem 8.3  frozen dissipation (Jacobian without d Theta/dq [q]) vs active-branch derivative: Newton
        convergence on a small Burgers slab with slab-local Rusanov speed s = max(|u_L|, |u_R|):
        active branch -> quadratic; frozen Theta -> linear, rate ~ jump size; and the difference quotient
        across a kink of s returns an element of the convex hull (Clarke), not of the B-subdifferential.
"""
import numpy as np
from t1_common import check, finish
from t7_common import make_slab, Euler, Burgers, Slab, project_state, thomas_factor, thomas_solve

rng = np.random.default_rng(8)
print("== Rem 8.1: conditioning vs Mach, raw (dimensional) and scaled; N = 3, K = 16, acoustic CFL 16")
rho0, c0 = 1.0e3, 1.5e3
d3 = np.array([rho0, rho0 * c0, rho0 * c0 ** 2])
print("    Mach | cond2(B_e) raw | scaled | Thomas backward error raw | scaled | kappa2(R) raw | scaled")
vals = {}
for mach in (1.0, 0.1, 1e-2, 1e-3):
    row = []
    for flux in ("roe",):
        sl = make_slab("euler", 3, 16, 16.0, mach, flux=flux, M=7, phi=0.25)
        D = np.kron(d3, np.ones(sl.n1 ** 2))
        out = []
        for scaled in (False, True):
            if scaled:
                Bd, Bl, Bu = sl.Bd, sl.Bl, sl.Bu
            else:                                              # dimensional system: J_dim = D J D^-1
                Bd, Bl, Bu = (D[None, :, None] * B / D[None, None, :] for B in (sl.Bd, sl.Bl, sl.Bu))
            cond = max(np.linalg.cond(B) for B in Bd)
            f = rng.standard_normal((sl.K, sl.b)) * (1.0 if scaled else D[None, :])
            x = thomas_solve(thomas_factor(Bd, Bl, Bu), Bl, Bu, f)
            r = np.einsum("ipq,iq->ip", Bd, x) - f
            r[1:] += np.einsum("ipq,iq->ip", Bl[1:], x[:-1])
            r[:-1] += np.einsum("ipq,iq->ip", Bu[:-1], x[1:])
            nrm = max(np.abs(B).sum(axis=2).max() for B in (Bd, Bl, Bu))
            berr = np.abs(r).max() / (3 * nrm * np.abs(x).max() + np.abs(f).max())
            out.append((cond, berr))
        A = Euler().A(np.array([1.0, mach, 1 / (1.4 * 0.4) + 0.5 * mach ** 2]))
        kr_s = np.linalg.cond(np.linalg.eig(A)[1])
        kr_r = np.linalg.cond(np.linalg.eig(d3[:, None] * A / d3[None, :])[1])
        vals[mach] = (out, kr_r, kr_s)
        print(f"   {mach:5g} | {out[0][0]:14.2e} | {out[1][0]:6.1e} | {out[0][1]:25.1e} | {out[1][1]:6.1e} |"
              f" {kr_r:13.2e} | {kr_s:6.1f}")
check("scaling by (rho0, rho0 c0, rho0 c0^2) reduces cond2 of the element block by > 1e5 at every Mach",
      all(v[0][0][0] > 1e5 * v[0][1][0] for v in vals.values()))
check("scaled blocks: cond2 grows by less than 30x from Mach 1 to Mach 1e-3 at fixed acoustic CFL "
      f"({vals[1.0][0][1][0]:.1e} -> {vals[1e-3][0][1][0]:.1e})", vals[1e-3][0][1][0] < 30 * vals[1.0][0][1][0])
check("eigenvector matrix of the scaled flux Jacobian: kappa2(R) < 10 for all Mach; raw > 1e3",
      all(v[2] < 10 and v[1] > 1e3 for v in vals.values()))

print("== Rem 8.3: frozen dissipation vs active-branch derivative (Burgers, s = max(|u_L|, |u_R|))")
ph = Burgers()
N, K, dt = 2, 6, 0.12
fun = lambda x, t: np.array([0.2 + np.sin(2 * np.pi * x) + 0 * t])
Uprev = project_state(fun, ph, N, K, dt)
prev_trace = np.einsum("a,icab->icb", np.ones(N + 1), Uprev)             # xi-coefficients of u_prev(., tau = +1)
sl = Slab(ph, N, K, dt, Uprev, M=2 * N + 1, flux="rusanov")              # ghost states fixed from here on


def F(U):
    sl.set_state(U, keep_ghost=True)                                      # s recomputed: the un-frozen residual
    return sl.residual(U, prev_trace)


def newton(mode, iters=15):
    U = Uprev.copy()
    hist = []
    for _ in range(iters):
        R = F(U)
        hist.append(np.abs(R).max())
        if hist[-1] < 1e-13:
            break
        if mode == "frozen":                                              # J without d Theta/dq [q]
            sl.jacobian()
            J = sl.dense()
        else:                                                             # derivative on the active branch
            n, h = R.size, 1e-7
            J = np.zeros((n, n))
            for c in range(n):
                e = np.zeros(n)
                e[c] = h
                J[:, c] = (F(U + e.reshape(U.shape)) - R).reshape(-1) / h
        U = U - np.linalg.solve(J, R.reshape(-1)).reshape(U.shape)
    return hist


ha, hf = newton("active"), newton("frozen")
print("   active-branch Newton:", " ".join(f"{h:.1e}" for h in ha))
print("   frozen-Theta  Newton:", " ".join(f"{h:.1e}" for h in hf))
rates = [hf[i + 1] / hf[i] for i in range(2, len(hf) - 2)]
check(f"active-branch derivative: {len(ha) - 1} Newton steps to {ha[-1]:.1e}; frozen Theta: {len(hf) - 1} steps to "
      f"{hf[-1]:.1e}, linear with contraction factors {min(rates):.3f}..{max(rates):.3f}",
      ha[-1] < 1e-11 and hf[-1] < 1e-11 and len(ha) < len(hf))
# kink of s(u_L, u_R) = max(|u_L|, |u_R|) at |u_L| = |u_R|: D^- = 1/2 (f_R - f_L) - 1/2 s (u_R - u_L)
uL, uR = 0.5, -0.5
g = lambda a, b: 0.25 * (b * b - a * a) - 0.5 * max(abs(a), abs(b)) * (b - a)
dplus = (g(uL + 1e-7, uR) - g(uL, uR)) / 1e-7            # branch s = |u_L|
dminus = (g(uL, uR) - g(uL - 1e-7, uR)) / 1e-7           # branch s = |u_R|
dcent = (g(uL + 1e-4, uR) - g(uL - 1e-4, uR)) / 2e-4     # straddles the kink
check(f"one-sided derivatives at the kink differ ({dplus:.3f} vs {dminus:.3f}); the centered difference "
      f"{dcent:.3f} is their mean: in Clarke's generalized Jacobian, not in the B-subdifferential",
      abs(dplus - dminus) > 0.1 and abs(dcent - 0.5 * (dplus + dminus)) < 1e-3)
finish()

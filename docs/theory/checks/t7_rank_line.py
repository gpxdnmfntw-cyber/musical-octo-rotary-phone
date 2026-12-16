"""T7 checks, Section 3: rank structure of the couplings, condensed line solve, bordered/junction Schur
complement, and the flop/memory model of Section 6.

  Prop 3.1  B_{i,i+1} = Lift^+ C^u_i Tr^-,  B_{i,i-1} = Lift^- C^l_i Tr^+  with r x r cores (r = m(N+1));
            rank = (N+1) rank(dD/dq) for constant states; spatial (per-stage) couplings have rank <= m.
  Prop 3.2  condensed line solve: the slab system is equivalent to a block-tridiagonal system for the
            2r traces per element; reproduces block-Thomas and the dense solve.
  Prop 3.3  arrowhead (network / bordered) system: pipes + junction unknowns + global scalars; the Schur
            complement on the border has the size of the border, needs one line solve per border column of
            E (rank-revealing: <= r per attached pipe end) and reproduces the dense solve.
  Sect 6    flop / memory model per element.
"""
import numpy as np
from t1_common import check, finish
from t7_common import make_slab, Slab, Euler, project_state, thomas_factor, thomas_solve, tau_mean, prec_line

rng = np.random.default_rng(2)


def factors(sl):
    m, n1 = sl.m, sl.n1
    I = np.eye(m * n1)
    op = sl.op
    Lp = np.kron(I, op.lp[:, None])            # b x r   (c, k) -> (c, k, j)
    Lm = np.kron(I, op.lm[:, None])
    Tp = np.kron(I, op.one[None, :])           # r x b   trace at xi = +1
    Tm = np.kron(I, op.alt[None, :])           # r x b   trace at xi = -1
    return Lp, Lm, Tp, Tm


print("== Prop 3.1: factored couplings and ranks")
for kind, mach, flux in (("burgers", None, "rusanov"), ("euler", 0.3, "roe"), ("euler", 0.3, "rusanov"),
                         ("euler", 1e-3, "roe")):
    for N in (2, 4):
        sl = make_slab(kind, N, 6, 8.0, mach, flux=flux, M=2 * N + 1, phi=0.25)
        Lp, Lm, Tp, Tm = factors(sl)
        Cu = np.linalg.pinv(Lp) @ sl.Bu @ np.linalg.pinv(Tm)
        Cl = np.linalg.pinv(Lm) @ sl.Bl @ np.linalg.pinv(Tp)
        d = max(np.abs(Lp @ Cu @ Tm - sl.Bu).max(), np.abs(Lm @ Cl @ Tp - sl.Bl).max()) / np.abs(sl.Bd).max()
        rk = max(np.linalg.matrix_rank(B) for B in list(sl.Bu[:-1]) + list(sl.Bl[1:]))
        Gu = tau_mean(sl, sl.G[2])
        rks = max(np.linalg.matrix_rank(G) for G in Gu[:-1])
        check(f"{kind} M={mach} {flux} N={N}: B_(i,i+-1) = Lift C Tr exactly ({d:.1e}); rank {rk} <= r = {sl.r}; "
              f"stage coupling rank {rks} <= m = {sl.m}", d < 1e-12 and rk <= sl.r and rks <= sl.m)
# constant state: rank = (N+1) rank(A^-/+)
ph = Euler()
for u0, exp_minus, exp_plus in ((0.3, 1, 2), (1.5, 0, 3)):
    N = 3
    const = lambda x, t: np.array([1 + 0 * x, u0 + 0 * x, 1 / (1.4 * 0.4) + 0.5 * u0 * u0 + 0 * x])
    U = project_state(const, ph, N, 4, 0.5)
    sl = Slab(ph, N, 4, 0.5, U, M=N, flux="roe")
    sl.jacobian()
    ru, rl = np.linalg.matrix_rank(sl.Bu[1], tol=1e-10), np.linalg.matrix_rank(sl.Bl[1], tol=1e-10)
    check(f"uniform Euler u/c = {u0}: rank B_(i,i+1) = {ru} = (N+1) rank(A^-) = {4 * exp_minus}, "
          f"rank B_(i,i-1) = {rl} = (N+1) rank(A^+) = {4 * exp_plus}", ru == 4 * exp_minus and rl == 4 * exp_plus)

print("== Prop 3.2: condensed (trace) line solve")


def condensed_solve(sl, f):
    K, b, r = sl.K, sl.b, sl.r
    Lp, Lm, Tp, Tm = factors(sl)
    Cu = np.linalg.pinv(Lp) @ sl.Bu @ np.linalg.pinv(Tm)
    Cl = np.linalg.pinv(Lm) @ sl.Bl @ np.linalg.pinv(Tp)
    T2 = np.vstack([Tm, Tp])                                        # 2r x b
    Binv = np.linalg.inv(sl.Bd)                                     # element inverses (the only b-size work)
    Yl = np.einsum("ipq,qs,ist->ipt", Binv, Lm, Cl)                 # b x r: response to t^+_{i-1}
    Yu = np.einsum("ipq,qs,ist->ipt", Binv, Lp, Cu)                 # b x r: response to t^-_{i+1}
    g = np.einsum("ipq,iq->ip", Binv, f)
    # interface system for z_i = (t^-_i, t^+_i): z_i + [T2 Yl_i] t^+_{i-1} + [T2 Yu_i] t^-_{i+1} = T2 g_i
    Zd = np.tile(np.eye(2 * r), (K, 1, 1))
    Zl, Zu = np.zeros((K, 2 * r, 2 * r)), np.zeros((K, 2 * r, 2 * r))
    Zl[:, :, r:] = np.einsum("pq,iqt->ipt", T2, Yl)
    Zu[:, :, :r] = np.einsum("pq,iqt->ipt", T2, Yu)
    z = thomas_solve(thomas_factor(Zd, Zl, Zu), Zl, Zu, g @ T2.T)
    x = g.copy()
    x[1:] -= np.einsum("ipt,it->ip", Yl[1:], z[:-1, r:])
    x[:-1] -= np.einsum("ipt,it->ip", Yu[:-1], z[1:, :r])
    return x


for kind, mach, flux, cfl in (("burgers", None, "rusanov", 64.0), ("euler", 0.3, "roe", 16.0),
                              ("euler", 1e-3, "rusanov", 256.0), ("euler", 1.0, "roe", 64.0)):
    N = 3
    sl = make_slab(kind, N, 8, cfl, mach, flux=flux, M=2 * N + 1, phi=0.25)
    f = rng.standard_normal((sl.K, sl.b))
    xd = np.linalg.solve(sl.dense(), f.reshape(-1)).reshape(sl.K, sl.b)
    xt = prec_line(sl)(f.reshape(-1)).reshape(sl.K, sl.b)
    xc = condensed_solve(sl, f)
    sc = np.abs(xd).max()
    e1, e2 = np.abs(xt - xd).max() / sc, np.abs(xc - xd).max() / sc
    check(f"{kind} M={mach} {flux} CFL {cfl:g}: block-Thomas vs dense {e1:.1e}; condensed vs dense {e2:.1e}",
          e1 < 1e-8 and e2 < 1e-8)

print("== Prop 3.3: arrowhead system (3 pipes, one junction with r unknowns, 2 global scalars)")
N = 2
pipes = [make_slab("euler", N, 5, 16.0, mach, flux="roe", M=2 * N + 1, phi=0.25) for mach in (0.05, 0.2, 0.4)]
b, r, K = pipes[0].b, pipes[0].r, pipes[0].K
Lp, Lm, Tp, Tm = factors(pipes[0])
nb = r + 2                                          # border: junction state (m per tau mode) + 2 globals
nP = 3 * K * b
E, F = np.zeros((nP, nb)), np.zeros((nb, nP))
for p in range(3):
    last = slice(p * K * b + (K - 1) * b, p * K * b + K * b)          # the pipe end attached to the junction
    E[last, :r] = Lp @ rng.standard_normal((r, r))                    # d(pipe rows)/d(junction): through the lift
    F[:r, last] = rng.standard_normal((r, r)) @ Tp                    # d(junction rows)/d(pipe): through the trace
    E[p * K * b:(p + 1) * K * b, r:] = 0.05 * rng.standard_normal((K * b, 2))   # globals -> all rows (feedback)
    F[r:, p * K * b:(p + 1) * K * b] = 0.05 * rng.standard_normal((2, K * b))   # observables: dense functionals
Jw = 5 * np.eye(nb) + rng.standard_normal((nb, nb))
Jfull = np.zeros((nP + nb, nP + nb))
for p in range(3):
    Jfull[p * K * b:(p + 1) * K * b, p * K * b:(p + 1) * K * b] = pipes[p].dense()
Jfull[:nP, nP:], Jfull[nP:, :nP], Jfull[nP:, nP:] = E, F, Jw
rhs = rng.standard_normal(nP + nb)
xd = np.linalg.solve(Jfull, rhs)
lines = [prec_line(p) for p in pipes]


def pipes_solve(v):
    return np.concatenate([lines[p](v[p * K * b:(p + 1) * K * b]) for p in range(3)])


Y = np.column_stack([pipes_solve(E[:, c]) for c in range(nb)])         # nb line solves per pipe
S = Jw - F @ Y
g = pipes_solve(rhs[:nP])
w = np.linalg.solve(S, rhs[nP:] - F @ g)
x = np.concatenate([g - Y @ w, w])
err = np.abs(x - xd).max() / np.abs(xd).max()
check(f"Schur complement of size {nb} (= junction + global unknowns) with {nb} line solves per pipe "
      f"reproduces the dense solve ({err:.1e})", err < 1e-8)

print("== Section 6: flop / memory model per element (leading terms; b = m n^2, r = m n, n = N+1, nc = ceil(n/2))")


def model(m, N):
    n = N + 1
    b, r, nc = m * n * n, m * n, (n + 1) // 2
    cz = 4.0                                              # real flops per complex multiply-add
    return {
        "BJ": (2 / 3 * b ** 3, 2 * b * b, b * b),
        "LINE dense": (14 / 3 * b ** 3, 6 * b * b, 3 * b * b),
        "LINE low-rank": (2 / 3 * b ** 3 + 4 * b * b * r + 2 * b * r * r, 2 * b * b + 8 * b * r, b * b + 4 * b * r),
        "KFD": (25 * m * n ** 3 + 25 * m ** 3, 4 * m * m * n * n + cz * 4 * m * n ** 3, 2 * m * n * n + 2 * m * m),
        "TDJ": (cz * nc * 2 / 3 * r ** 3, cz * nc * 2 * r * r + cz * 4 * b * n, 2 * nc * r * r),
        "TDL low-rank": (cz * nc * (2 / 3 * r ** 3 + 4 * r * r * m + 2 * r * m * m),
                         cz * nc * (2 * r * r + 8 * r * m) + cz * 4 * b * n, 2 * nc * (r * r + 4 * r * m)),
        "TDL dense": (cz * nc * 14 / 3 * r ** 3, cz * nc * 6 * r * r + cz * 4 * b * n, 2 * nc * 3 * r * r),
        "pMGx0 coarse": (2 / 3 * r ** 3 + 4 * r * r * m + 2 * r * m * m, 2 * r * r + 8 * r * m, r * r + 4 * r * m),
    }


for m, N in ((3, 2), (3, 4), (3, 8), (13, 2), (13, 4), (13, 6)):
    mod = model(m, N)
    bj = mod["BJ"]
    print(f"   m={m:2d} N={N}: b={m*(N+1)**2:4d} r={m*(N+1):3d} | setup, apply, memory relative to BJ "
          f"({bj[0]:.1e} flops, {bj[1]:.1e} flops, {bj[2]:.1e} reals)")
    for k, v in mod.items():
        print(f"        {k:14s} setup {v[0]/bj[0]:8.4f}   apply {v[1]/bj[1]:7.4f}   memory {v[2]/bj[2]:7.4f}")
mod = model(13, 4)
check("m=13, N=4: TDL (low-rank) setup is cheaper than one block-Jacobi LU and > 5x cheaper than the "
      "low-rank exact line solve", mod["TDL low-rank"][0] < mod["BJ"][0] and 5 * mod["TDL low-rank"][0] < mod["LINE low-rank"][0])
finish()

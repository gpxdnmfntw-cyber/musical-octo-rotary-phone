"""T6 checks: linear acoustics on a star network (Props. 3.5, 4.2, 4.3, 7.1 of the chapter), space-time Chebyshev DG.

  p_t + kappa u_s = 0,  u_t + p_s/rho = 0  in every pipe (s=0 at the node),  kappa = rho c^2.
 Direct junction (V=0):  p*_i = p_J,  sum_i A_i u*_i = 0,           p*_i - rho c u*_i = p_i - rho c u_i
 Volume node (V>0):      p*_i = p_J,  (V/kappa) dp_J/dt = -sum_i A_i u*_i,   same characteristic rows
 A1  conservation of sum_i A_i int p/kappa (+ V p_J/kappa) to round-off
 A2  discrete energy non-increasing; junction power sum_i A_i p*_i u*_i = 0 (V=0) at every tau node
 A3  reflection/transmission of a pulse: R = 2 A_1/sum(A) - 1,  T = 2 A_1/sum(A)
 A4  Jacobian structure: pipes couple only through the junction unknowns; block elimination of the pipes
     (Schur complement on the junction unknowns) reproduces the monolithic solve; coupling ranks
"""
import numpy as np
from t6_common import check, finish, Ops, pipe_residual, project, vander

rho, c = 1.3, 1.0
kap = rho * c * c


class Acoustic:
    m = 2

    def flux(s, u, par):
        return np.stack([kap * u[:, 1], u[:, 0] / rho], axis=1)

    def source(s, u, par):
        return np.zeros_like(u)

    def numflux(s, qL, qR, par):                       # exact upwind flux
        ph = 0.5 * (qL[0] + qR[0]) - 0.5 * rho * c * (qR[1] - qL[1])
        uh = 0.5 * (qL[1] + qR[1]) - 0.5 * (qR[0] - qL[0]) / (rho * c)
        return np.stack([kap * uh, ph / rho])

    def mirror(s, q):
        return np.stack([q[0], -q[1]])


class Net:
    def __init__(s, A, L, K, N, Nt, dt, V=0.0):
        s.A, s.L, s.K, s.dt, s.V = np.asarray(A, float), np.asarray(L, float), K, dt, V
        s.P = len(A)
        s.o = Ops(N, Nt, Mx=N, Mt=Nt)                  # linear problem: no padding needed
        s.ds = s.L / K
        s.nU = K * 2 * (Nt + 1) * (N + 1)
        s.nt = Nt + 1
        s.nJ = 2 * s.P * s.nt + s.nt
        s.n = s.P * s.nU + s.nJ
        s.mod = Acoustic()

    def residual(s, x, Uend, pJprev):
        o = s.o
        U = x[:s.P * s.nU].reshape(s.P, s.K, 2, o.Nt + 1, o.N + 1)
        W = x[s.P * s.nU:s.P * s.nU + 2 * s.P * s.nt].reshape(s.P, 2, s.nt)     # (p*,u*) at tau nodes
        z = x[-s.nt:]                                   # V=0: p_J at tau nodes; V>0: Chebyshev coefficients of p_J
        out, jr = [], []
        for i in range(s.P):
            Fst = np.stack([kap * W[i, 1], W[i, 0] / rho])
            R, _ = pipe_residual(U[i], Uend[i], Fst, o, s.mod, s.dt, s.ds[i], {})
            out.append(R.ravel())
            tr = np.einsum("tb,cba,a->ct", o.Et, U[i, 0], o.sx)
            pJ = z if s.V == 0 else o.Et @ z
            jr.append((W[i, 0] - tr[0]) - rho * c * (W[i, 1] - tr[1]))
            jr.append(W[i, 0] - pJ)
        net = np.einsum("p,pt->t", s.A, W[:, 1])
        if s.V == 0:
            jr.append(net)
        else:
            jr.append(o.GtD @ z + o.st * (o.st @ z - pJprev) + 0.5 * s.dt * kap / s.V * (o.Pt @ net))
        return np.concatenate(out + jr)

    def matrix(s):
        z = np.zeros((s.P, s.K, 2, s.o.N + 1))
        r0 = s.residual(np.zeros(s.n), z, 0.0)
        M = np.empty((s.n, s.n))
        for j in range(s.n):
            e = np.zeros(s.n)
            e[j] = 1
            M[:, j] = s.residual(e, z, 0.0) - r0
        return M

    def rhs(s, Uend, pJprev):
        return -s.residual(np.zeros(s.n), Uend, pJprev)

    def end(s, x):
        U = x[:s.P * s.nU].reshape(s.P, s.K, 2, s.o.Nt + 1, s.o.N + 1)
        return U.sum(axis=3), (x[-s.nt:].sum() if s.V > 0 else 0.0)

    def mass_energy(s, Uend, pJ):
        o = s.o
        Gx = o.Gx
        m = e = 0.0
        for i in range(s.P):
            m += s.A[i] * 0.5 * s.ds[i] * np.einsum("ka,a->", Uend[i][:, 0], o.wx) / kap
            e += s.A[i] * 0.5 * s.ds[i] * (np.einsum("ka,ab,kb->", Uend[i][:, 0], Gx, Uend[i][:, 0]) / (2 * kap)
                                           + 0.5 * rho * np.einsum("ka,ab,kb->", Uend[i][:, 1], Gx, Uend[i][:, 1]))
        if s.V > 0:
            m += s.V * pJ / kap
            e += s.V * pJ ** 2 / (2 * kap)
        return m, e


A = [1.0, 0.6, 0.8]
L = [1.0, 1.0, 1.0]
a0, wdt = 1.0, 0.07


def pulse(i):
    def f(sv):
        p = a0 * np.exp(-((sv - 0.5) / wdt) ** 2) if i == 0 else 0 * sv
        return np.stack([p, -p / (rho * c)])            # travels towards the node (decreasing s)
    return f


for V in (0.0, 0.2):
    name = "direct junction" if V == 0 else "volume node V=0.2"
    net = Net(A, L, K=10, N=5, Nt=3, dt=0.05, V=V)
    M = net.matrix()
    Uend = np.array([project(pulse(i), net.K, net.ds[i], net.o) for i in range(3)])
    pJ = 0.0
    m0, e0 = net.mass_energy(Uend, pJ)
    dm = 0.0
    en = [e0]
    jpow = 0.0
    lu = np.linalg.inv(M)
    for n in range(18):
        x = lu @ net.rhs(Uend, pJ)
        Uend, pJ = net.end(x)
        m, e = net.mass_energy(Uend, pJ)
        dm = max(dm, abs(m - m0))
        en.append(e)
        W = x[net.P * net.nU:net.P * net.nU + 2 * net.P * net.nt].reshape(net.P, 2, net.nt)
        jpow = max(jpow, np.max(np.abs(np.einsum("p,pt->t", net.A, W[:, 0] * W[:, 1]))))
    en = np.array(en)
    check("A1 %s: sum A int p/kappa (+V p_J/kappa) conserved over 18 slabs" % name, dm < 1e-13, "max change %.1e (initial %.3f)" % (dm, m0))
    check("A2 %s: discrete energy non-increasing, total loss small" % name, np.all(np.diff(en) < 1e-14) and en[-1] > 0.97 * en[0],
          "E_end/E_0 = %.6f" % (en[-1] / en[0]))
    if V == 0:
        check("A2 direct junction: junction power sum A p* u* = 0 at every tau node", jpow < 1e-13, "max %.1e" % jpow)
        sv = np.linspace(0.05, 0.95, 721)
        amp = []
        for i in range(3):
            k = np.minimum((sv / net.ds[i]).astype(int), net.K - 1)
            xi = 2 * (sv - k * net.ds[i]) / net.ds[i] - 1
            pv = np.array([vander(net.o.N, x_)[0] @ Uend[i][k_, 0] for x_, k_ in zip(xi, k)])
            amp.append(pv[np.argmax(np.abs(pv))])
        Rth = 2 * A[0] / sum(A) - 1
        Tth = 2 * A[0] / sum(A)
        err = max(abs(amp[0] - Rth * a0), abs(amp[1] - Tth * a0), abs(amp[2] - Tth * a0))
        check("A3 pulse amplitudes after the junction: reflected %.4f (theory %.4f), transmitted %.4f, %.4f (theory %.4f)"
              % (amp[0], Rth, amp[1], amp[2], Tth), err < 5e-3, "max err %.1e" % err)
    # ---- A4 structure and Schur complement
    nP = net.P * net.nU
    T_, B_, C_, D_ = M[:nP, :nP], M[:nP, nP:], M[nP:, :nP], M[nP:, nP:]
    off = 0.0
    for i in range(3):
        for j in range(3):
            if i != j:
                off = max(off, np.max(np.abs(T_[i * net.nU:(i + 1) * net.nU, j * net.nU:(j + 1) * net.nU])))
    nb = net.nU // net.K
    T0 = T_[:net.nU, :net.nU]
    far = max(np.max(np.abs(T0[a * nb:(a + 1) * nb, b * nb:(b + 1) * nb])) for a in range(net.K) for b in range(net.K) if abs(a - b) > 1)
    rB = [np.linalg.matrix_rank(B_[i * net.nU:(i + 1) * net.nU], tol=1e-10) for i in range(3)]
    rC = [np.linalg.matrix_rank(C_[:, i * net.nU:(i + 1) * net.nU], tol=1e-10) for i in range(3)]
    supp = max(np.max(np.abs(B_[i * net.nU + nb:(i + 1) * net.nU])) for i in range(3))
    check("A4 %s: no pipe-pipe blocks; each pipe block tridiagonal in the element index" % name, off == 0.0 and far == 0.0)
    check("A4 %s: pipe-junction coupling confined to the first element, rank <= m(Nt+1)=8; junction-pipe rank <= Nt+1=4" % name,
          supp == 0.0 and max(rB) <= 8 and max(rC) <= 4, "rank B_i = %s, rank C_i = %s" % (rB, rC))
    b = np.random.default_rng(0).standard_normal(net.n)
    xd = np.linalg.solve(M, b)
    y = np.empty(nP)
    TinvB = np.empty((nP, net.nJ))
    for i in range(3):                                  # independent pipe solves (stand-in for block-Thomas sweeps)
        sl = slice(i * net.nU, (i + 1) * net.nU)
        sol = np.linalg.solve(T_[sl, sl], np.column_stack([b[sl], B_[sl]]))
        y[sl], TinvB[sl] = sol[:, 0], sol[:, 1:]
    Sc = D_ - C_ @ TinvB
    xJ = np.linalg.solve(Sc, b[nP:] - C_ @ y)
    xs = np.concatenate([y - TinvB @ xJ, xJ])
    check("A4 %s: Schur complement on the %d junction unknowns reproduces the monolithic solve (n=%d)" % (name, net.nJ, net.n),
          np.max(np.abs(xs - xd)) < 1e-10 * np.max(np.abs(xd)), "rel. diff %.1e, cond(S) = %.1e" % (np.max(np.abs(xs - xd)) / np.max(np.abs(xd)), np.linalg.cond(Sc)))
finish()

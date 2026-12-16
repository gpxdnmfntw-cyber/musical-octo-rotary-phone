"""T1 checks, Sections 5 and 7: linear space-time slab (constant-coefficient hyperbolic systems).

Verifies (float64, NumPy):
  Prop 7.1  discrete energy identity for upwind fluctuations, scalar advection and symmetric
            acoustics:  ||u^{n+1}||^2 + ||[u]_{t^n}||^2 + sum_faces int [u]^T |A| [u] dt = ||u^n||^2
  Rem  7.3  measured L^2 convergence order at the final time, CFL 0.5 and 10 (expect N+1)
  Prop 5.2  off-diagonal Jacobian blocks have rank rank(dD^-/+) (N+1) <= m (N+1): upwind
            (rank(A^-/+)(N+1)) and Rusanov for a 3x3 system (dD^-/dq_R = (A - s I)/2,
            dD^+/dq_L = -(A + s I)/2, assembled into the coupling blocks; full rank m(N+1) for
            s > rho(A), rank drop by (N+1) per eigenvalue equal to +-s for s = rho(A))
  Rem  5.4  element-block-Jacobi: spectral radius of the trace-transfer map vs CFL, full
            (unrestarted) GMRES iteration counts vs CFL (advection) and vs Mach number at material
            CFL 1 (acoustics); finite-termination cap rank(E) + 1, E = I - P^{-1} G (iteration counts
            at the cap are NOT points on a growth law)
  Rem  5.5  line solve: block-Thomas (block LU without pivoting across blocks) on a non-periodic
            chain reproduces the dense solve (advection CFL 64, acoustics M = 0.01, 0.001).
            Cost ratios are NOT measured here (see the chapter for the review measurements).
Ordering of unknowns: [element][component][tau][xi] (xi fastest).
"""
import numpy as np
from t1_common import check, finish, dmat, lift, mass, gauss, vander


def split(A):
    lam, R = np.linalg.eig(A)
    Ri = np.linalg.inv(R)
    Ap = (R * np.maximum(lam, 0)) @ Ri
    Am = (R * np.minimum(lam, 0)) @ Ri
    return Ap.real, Am.real


def slab_blocks(A, N, nu):
    """Scaled residual (dt/2 x strong form):  diag block Ad, coupling to left (i-1) Al,
    to right (i+1) Ar, and the map Bp from the previous slab's coefficients of the same element."""
    m = A.shape[0]
    n1 = N + 1
    I_m, I_n = np.eye(m), np.eye(n1)
    D = dmat(N)
    lp, lm = lift(N, +1), lift(N, -1)
    one, alt = np.ones(n1), (-1.0) ** np.arange(n1)
    Ap, Am = split(A)
    Lt = D + np.outer(lm, alt)
    Ad = (np.kron(I_m, np.kron(Lt, I_n))
          + nu * np.kron(A, np.kron(I_n, D))
          - nu * np.kron(Am, np.kron(I_n, np.outer(lp, one)))   # D^- at right face: A^-(u_{i+1}(-1) - u_i(+1))
          + nu * np.kron(Ap, np.kron(I_n, np.outer(lm, alt))))  # D^+ at left face: A^+(u_i(-1) - u_{i-1}(+1))
    Ar = nu * np.kron(Am, np.kron(I_n, np.outer(lp, alt)))
    Al = -nu * np.kron(Ap, np.kron(I_n, np.outer(lm, one)))
    Bp = np.kron(I_m, np.kron(np.outer(lm, one), I_n))         # + l^-(tau) u^prev(xi, +1) on the RHS
    return Ad, Al, Ar, Bp


def assemble(A, N, K, nu):
    Ad, Al, Ar, Bp = slab_blocks(A, N, nu)
    b = Ad.shape[0]
    G = np.zeros((K * b, K * b))
    for i in range(K):
        G[i*b:(i+1)*b, i*b:(i+1)*b] = Ad
        j = (i - 1) % K
        G[i*b:(i+1)*b, j*b:(j+1)*b] += Al
        j = (i + 1) % K
        G[i*b:(i+1)*b, j*b:(j+1)*b] += Ar
    return G, Bp, b


def gmres(Aop, rhs, Pinv=None, tol=1e-10, maxit=None):
    """Right-preconditioned full GMRES (Givens rotations); returns #iterations to ||r||/||b|| < tol."""
    n = len(rhs)
    maxit = maxit or n
    beta = np.linalg.norm(rhs)
    Q = np.zeros((maxit + 1, n))
    H = np.zeros((maxit + 1, maxit))
    cs, sn = np.zeros(maxit), np.zeros(maxit)
    g = np.zeros(maxit + 1)
    g[0] = beta
    Q[0] = rhs / beta
    for k in range(maxit):
        w = Aop(Pinv(Q[k]) if Pinv else Q[k])
        for _ in range(2):                                   # classical GS, twice
            h = Q[:k + 1] @ w
            w -= h @ Q[:k + 1]
            H[:k + 1, k] += h
        H[k + 1, k] = np.linalg.norm(w)
        for j in range(k):
            a, b = H[j, k], H[j + 1, k]
            H[j, k], H[j + 1, k] = cs[j] * a + sn[j] * b, -sn[j] * a + cs[j] * b
        r = np.hypot(H[k, k], H[k + 1, k])
        cs[k], sn[k] = H[k, k] / r, H[k + 1, k] / r
        H[k, k], H[k + 1, k] = r, 0.0
        g[k + 1] = -sn[k] * g[k]
        g[k] = cs[k] * g[k]
        if abs(g[k + 1]) / beta < tol:
            return k + 1
        Q[k + 1] = w / np.linalg.norm(w)
    return maxit


rng = np.random.default_rng(7)

# ------------------------------------------------------------------ Prop 7.1 energy identity
print("== Prop 7.1: discrete energy identity (upwind fluctuations, any CFL)")


def energy_terms(A, N, K, nu, ds, dt):
    m = A.shape[0]
    n1 = N + 1
    G, Bp, b = assemble(A, N, K, nu)
    prev = rng.standard_normal((K, b))
    U = np.linalg.solve(G, np.concatenate([Bp @ p for p in prev])).reshape(K, m, n1, n1)
    P = prev.reshape(K, m, n1, n1)
    Mm = mass(N)
    one, alt = np.ones(n1), (-1.0) ** np.arange(n1)
    Ap, Am = split(A)
    absA = Ap - Am
    E_old = E_new = J_t = J_s = 0.0
    for i in range(K):
        for c in range(m):
            old = one @ P[i, c]           # u^n_-(xi) = previous slab at tau = +1
            new = one @ U[i, c]           # u(xi, tau = +1)
            start = alt @ U[i, c]         # u(xi, tau = -1)
            E_old += ds / 2 * old @ Mm @ old
            E_new += ds / 2 * new @ Mm @ new
            J_t += ds / 2 * (start - old) @ Mm @ (start - old)
        jump = np.array([U[i, c] @ alt - U[(i - 1) % K, c] @ one for c in range(m)])  # [u] in tau-coeffs, (m, n1)
        J_s += dt / 2 * np.einsum("ap,ab,pq,bq->", jump, absA, Mm, jump)
    return E_old, E_new, J_t, J_s


for label, A in (("scalar advection a=1", np.array([[1.0]])),
                 ("acoustics u0=0.3, c=1", np.array([[0.3, 1.0], [1.0, 0.3]]))):
    for N in (1, 3, 5):
        for nu in (0.3, 10.0):
            K = 9
            ds = 1.0 / K
            dt = nu * ds
            Eo, En, Jt, Js = energy_terms(A, N, K, nu, ds, dt)
            defect = abs(En + Jt + Js - Eo) / Eo
            check(f"{label}, N={N}, CFL={nu}: ||u^n+1||^2 + jumps = ||u^n||^2 (rel. defect {defect:.1e}), "
                  f"decay {En/Eo:.4f}", defect < 1e-11 and En <= Eo)

# ------------------------------------------------------------------ Rem 7.3 convergence
print("\n== Rem 7.3: L^2 convergence at the final time, linear advection, u0 = sin(2 pi s), T = 1")
gx, gw = gauss(N=24) if False else gauss(24)


def advect_error(N, K, nu, T=1.0):
    A = np.array([[1.0]])
    ds = 1.0 / K
    dt = nu * ds
    nslab = int(round(T / dt))
    assert abs(nslab * dt - T) < 1e-12
    G, Bp, b = assemble(A, N, K, nu)
    Ginv = np.linalg.inv(G)
    Vg = vander(N, gx)
    Mi = np.linalg.inv(mass(N))
    prev = np.zeros((K, b))
    for i in range(K):
        s = i * ds + ds / 2 * (1 + gx)
        c = Mi @ (Vg.T @ (gw * np.sin(2 * np.pi * s)))     # L^2 projection onto P_N
        P = np.zeros((N + 1, N + 1))
        P[0, :] = c          # constant in tau => trace at tau=+1 equals c
        prev[i] = P.ravel()
    for _ in range(nslab):
        U = (Ginv @ np.concatenate([Bp @ p for p in prev])).reshape(K, b)
        prev = U
    err2 = 0.0
    for i in range(K):
        s = i * ds + ds / 2 * (1 + gx)
        uend = np.ones(N + 1) @ prev[i].reshape(N + 1, N + 1)
        err2 += ds / 2 * np.sum(gw * (Vg @ uend - np.sin(2 * np.pi * (s - T))) ** 2)
    return np.sqrt(err2)


rates = {}
for nu, Ks in ((0.5, (8, 16, 32)), (10.0, (20, 40, 80))):
    for N in (1, 2, 3, 4):
        if nu == 10.0 and N == 4:
            Ks_ = (20, 40)
        else:
            Ks_ = Ks
        e = [advect_error(N, K, nu) for K in Ks_]
        r = [np.log2(e[k] / e[k + 1]) for k in range(len(e) - 1)]
        rates[(nu, N)] = r[-1]
        print(f"   CFL={nu:4.1f} N={N} K={Ks_}: errors {[f'{v:.2e}' for v in e]} rates {[round(v, 2) for v in r]}")
for (nu, N), r in rates.items():
    check(f"CFL={nu}, N={N}: final-time L2 order >= N+1-0.3 (observed {r:.2f})", r > N + 1 - 0.3)

print("\n   accuracy vs CFL at fixed mesh (N=3, K=20):")
for nu in (0.5, 1.0, 2.0, 4.0, 10.0, 20.0):
    print(f"   CFL={nu:5.1f}: L2 error at T=1: {advect_error(3, 20, nu):.3e}")

# ------------------------------------------------------------------ Prop 7.2 MOL equivalence
print("\n== Prop 7.2: slab-end map == R_(N,N+1)(dt L_h) (space-time DG = time DG of the spatial DG)")
from math import factorial


def pade_mat(Z, k, j):
    P = sum(factorial(k) * factorial(k + j - i) / (factorial(k + j) * factorial(i) * factorial(k - i))
            * np.linalg.matrix_power(Z, i) for i in range(k + 1))
    Q = sum(factorial(j) * factorial(k + j - i) / (factorial(k + j) * factorial(i) * factorial(j - i))
            * np.linalg.matrix_power(-Z, i) for i in range(j + 1))
    return np.linalg.solve(Q, P)


for label, A in (("advection", np.array([[1.0]])), ("acoustics", np.array([[0.3, 1.0], [1.0, 0.3]]))):
    for N in (1, 2, 4):
        for nu in (0.5, 5.0):
            K = 6
            m = A.shape[0]
            n1 = N + 1
            G, Bp, b = assemble(A, N, K, nu)
            # spatial operator: same assembly with the tau factor removed (dt/2 * d/dt u = -nu S u)
            Gs, _, _ = assemble(A, N, K, nu)
            Lt_part = np.kron(np.eye(K * m), np.kron(dmat(N) + np.outer(lift(N, -1), (-1.0) ** np.arange(n1)), np.eye(n1)))
            Sfull = (Gs - Lt_part) / nu      # acts on tau x xi; extract the xi-part (identity in tau)
            # restrict to tau-constant functions: rows/cols with tau index 0
            idx = [((e * m + c) * n1 + 0) * n1 + i for e in range(K) for c in range(m) for i in range(n1)]
            S = Sfull[np.ix_(idx, idx)]
            Z = -2.0 * nu * S
            Rz = pade_mat(Z, N, N + 1)
            # slab-end operator from the space-time solve: prev trace -> new trace at tau = +1
            Ginv = np.linalg.inv(G)
            E = np.zeros((K * m * n1, K * m * n1))
            for col, gi in enumerate(idx):
                prev = np.zeros(K * b)
                prev[gi] = 1.0       # tau-constant previous-slab function => trace at tau=+1 is e_i
                rhs = np.concatenate([Bp @ prev[e*b:(e+1)*b] for e in range(K)])
                U = (Ginv @ rhs).reshape(K * m, n1, n1)
                E[:, col] = np.concatenate([np.ones(n1) @ U[r] for r in range(K * m)])
            err = np.abs(E - Rz).max() / np.abs(Rz).max()
            check(f"{label}, N={N}, CFL={nu}: slab-end map equals R_(N,N+1)(-2 nu S) (rel. diff {err:.1e}; matrix Pade evaluation by powers loses digits for large CFL)", err < 1e-8)

# ------------------------------------------------------------------ Prop 5.2 coupling rank
print("\n== Prop 5.2: rank of face-coupling blocks")
for label, A in (("scalar a=1", np.array([[1.0]])),
                 ("acoustics M=0.3", np.array([[0.3, 1.0], [1.0, 0.3]]))):
    for N in (2, 4):
        Ad, Al, Ar, Bp = slab_blocks(A, N, 1.0)
        Ap, Am = split(A)
        rl, rr = np.linalg.matrix_rank(Al), np.linalg.matrix_rank(Ar)
        el = np.linalg.matrix_rank(Ap) * (N + 1)
        er = np.linalg.matrix_rank(Am) * (N + 1)
        check(f"{label}, N={N}: rank(left coupling)={rl}=={el}, rank(right coupling)={rr}=={er}, "
              f"block size {Ad.shape[0]}", rl == el and rr == er)


def rusanov_couplings(A, s, N, nu=1.0):
    """Coupling blocks of the linear Rusanov scheme D^-+ = (A (q_R - q_L) -+ s (q_R - q_L))/2:
    element i <- element i+1 through dD^-/dq_R = (A - sI)/2 (lifted with l^+, trace at xi = -1),
    element i <- element i-1 through dD^+/dq_L = -(A + sI)/2 (lifted with l^-, trace at xi = +1)."""
    m, n1 = A.shape[0], N + 1
    lp, lm = lift(N, +1), lift(N, -1)
    one, alt = np.ones(n1), (-1.0) ** np.arange(n1)
    dDm_dqR = 0.5 * (A - s * np.eye(m))
    dDp_dqL = -0.5 * (A + s * np.eye(m))
    Ar = nu * np.kron(dDm_dqR, np.kron(np.eye(n1), np.outer(lp, alt)))
    Al = nu * np.kron(dDp_dqL, np.kron(np.eye(n1), np.outer(lm, one)))
    return Al, Ar, dDp_dqL, dDm_dqR


Q3, _ = np.linalg.qr(rng.standard_normal((3, 3)))
A3 = Q3 @ np.diag([1.0, -0.5, 2.0]) @ Q3.T              # generic (non-diagonal) 3x3, rho(A3) = 2
for N in (2, 4):
    for sfac in (1.2, 1.0):
        Al, Ar, dl, dr = rusanov_couplings(A3, sfac * 2.0, N)
        rl, rr = np.linalg.matrix_rank(Al), np.linalg.matrix_rank(Ar)
        el, er = np.linalg.matrix_rank(dl) * (N + 1), np.linalg.matrix_rank(dr) * (N + 1)
        full = (sfac > 1.0)
        check(f"Rusanov 3x3, s = {sfac} rho(A), N={N}: rank(left)={rl}=={el}, rank(right)={rr}=={er}"
              + (f" == m(N+1) = {3*(N+1)}" if full else " (s = rho(A): one eigenvalue of A -+ sI vanishes)"),
              rl == el and rr == er and ((rl == rr == 3 * (N + 1)) if full else (rr == 2 * (N + 1))))

# ------------------------------------------------------------------ Rem 5.4 block Jacobi
print("\n== Rem 5.4: element-block-Jacobi preconditioning")
for N in (2, 4):
    for nu in (0.1, 0.5, 1, 2, 5, 10, 50):
        Ad, Al, Ar, Bp = slab_blocks(np.array([[1.0]]), N, nu)
        T = np.linalg.solve(Ad, Al)
        rho = max(abs(np.linalg.eigvals(T)))
        rates[("rho", N, nu)] = rho
        print(f"   advection N={N} CFL={nu:5.1f}: spectral radius of block-Jacobi transfer map {rho:.4f}")
check("transfer-map spectral radius < 1 for all CFL and -> 1 as CFL grows (N=2,4)",
      all(rates[("rho", N, nu)] < 1 for N in (2, 4) for nu in (0.1, 0.5, 1, 2, 5, 10, 50))
      and all(rates[("rho", N, 50)] > rates[("rho", N, 1)] for N in (2, 4)))

K = 64


def precond_rank(G, b, K):
    """rank(E), E = I - blockdiag(G)^{-1} G (the inter-element part of the preconditioned operator)."""
    E = -G.copy()
    for i in range(K):
        sl = slice(i * b, (i + 1) * b)
        E[sl, :] = -np.linalg.solve(G[sl, sl], G[sl, :])
        E[sl, sl] += np.eye(b)
    return np.linalg.matrix_rank(E)


its = {}
for nu in (0.1, 1, 4, 16, 64, 256):
    G, Bp, b = assemble(np.array([[1.0]]), 3, K, nu)
    blocks = [np.linalg.inv(G[i*b:(i+1)*b, i*b:(i+1)*b]) for i in range(K)]
    Pinv = lambda v: np.concatenate([blocks[i] @ v[i*b:(i+1)*b] for i in range(K)])
    rhs = rng.standard_normal(K * b)
    none = gmres(lambda v: G @ v, rhs) if nu <= 64 else -1
    its[nu] = (none, gmres(lambda v: G @ v, rhs, Pinv))
    print(f"   advection N=3 K={K} CFL={nu:5.1f}: full GMRES its (1e-10) none={its[nu][0]:4d}  "
          f"block-Jacobi={its[nu][1]:4d}   (n = {K*b})")
rkE = precond_rank(*assemble(np.array([[1.0]]), 3, K, 64.0)[::2], K)
print(f"   rank(E) = {rkE} = K (N+1): full GMRES terminates after at most {rkE + 1} iterations for any CFL")
check("block-Jacobi GMRES iterations grow with CFL (advection, CFL 1 -> 16)", its[16][1] > 4 * its[1][1])
check(f"advection: CFL 64 and 256 both hit the finite-termination cap rank(E)+1 = {rkE + 1} "
      f"({its[64][1]}, {its[256][1]}); unpreconditioned CFL 64 = n (no convergence before exhaustion)",
      rkE == K * 4 and its[64][1] == its[256][1] == rkE + 1 and its[64][0] == K * 4 * 4)

print("   linear acoustics, material CFL u0 dt/ds = 1, acoustic CFL = 1/Mach:")
itsM = {}
for Mach in (1.0, 0.3, 0.1, 0.03, 0.01, 0.001):
    c = 1.0 / Mach
    A = np.array([[1.0, c], [c, 1.0]])        # u0 = 1; nu = dt/ds = 1
    G, Bp, b = assemble(A, 2, K, 1.0)
    blocks = [np.linalg.inv(G[i*b:(i+1)*b, i*b:(i+1)*b]) for i in range(K)]
    Pinv = lambda v: np.concatenate([blocks[i] @ v[i*b:(i+1)*b] for i in range(K)])
    rhs = rng.standard_normal(K * b)
    itsM[Mach] = gmres(lambda v: G @ v, rhs, Pinv)
    print(f"   Mach={Mach:6.3f} (acoustic CFL {c:7.1f}), N=2, K={K}: block-Jacobi full GMRES its = {itsM[Mach]:4d} "
          f"(n = {K*b})")
G, _, b = assemble(np.array([[1.0, 100.0], [100.0, 1.0]]), 2, K, 1.0)
rkM = precond_rank(G, b, K)
print(f"   rank(E) = {rkM} = K (rank A^+ + rank A^-)(N+1)")
check("block-Jacobi GMRES iterations degrade as Mach -> 0 at fixed material CFL (M = 1 -> 0.1)",
      itsM[0.1] > 4 * itsM[1.0])
check(f"acoustics: M = 0.01 and 0.001 both hit the finite-termination cap rank(E)+1 = {rkM + 1} "
      f"({itsM[0.01]}, {itsM[0.001]})", rkM == K * 6 and itsM[0.01] == itsM[0.001] == rkM + 1)

# ------------------------------------------------------------------ Rem 5.5 line solve exactness
print("\n== Rem 5.5: block-Thomas line solve on a non-periodic chain reproduces the dense solve")


def block_thomas(Ad, Al, Ar, K, rhs):
    b = Ad.shape[0]
    r = rhs.reshape(K, b).copy()
    S = [Ad.copy()]
    for i in range(1, K):                    # forward elimination: S_i = Ad - Al S_{i-1}^{-1} Ar
        X = np.linalg.solve(S[i - 1], np.column_stack([Ar, r[i - 1]]))
        S.append(Ad - Al @ X[:, :-1])
        r[i] -= Al @ X[:, -1]
    x = np.zeros((K, b))
    x[K - 1] = np.linalg.solve(S[K - 1], r[K - 1])
    for i in range(K - 2, -1, -1):
        x[i] = np.linalg.solve(S[i], r[i] - Ar @ x[i + 1])
    return x.ravel()


for label, A, N, nu in (("advection CFL 64", np.array([[1.0]]), 3, 64.0),
                        ("acoustics M=0.01", np.array([[1.0, 100.0], [100.0, 1.0]]), 2, 1.0),
                        ("acoustics M=0.001, nu=10", np.array([[1.0, 1000.0], [1000.0, 1.0]]), 2, 10.0)):
    Ad, Al, Ar, Bp = slab_blocks(A, N, nu)
    b = Ad.shape[0]
    G = np.zeros((K * b, K * b))
    for i in range(K):
        G[i*b:(i+1)*b, i*b:(i+1)*b] = Ad
        if i > 0:
            G[i*b:(i+1)*b, (i-1)*b:i*b] = Al
        if i < K - 1:
            G[i*b:(i+1)*b, (i+1)*b:(i+2)*b] = Ar
    rhs = rng.standard_normal(K * b)
    x = block_thomas(Ad, Al, Ar, K, rhs)
    xd = np.linalg.solve(G, rhs)
    rel = np.linalg.norm(x - xd) / np.linalg.norm(xd)
    check(f"{label}, K={K}: block-Thomas == dense solve (rel. diff {rel:.1e})", rel < 1e-11)
finish()

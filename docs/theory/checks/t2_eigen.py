"""T2 checks: eigenstructure of J(q) = df/dq + B(q) for n = 2, 3 (stiffened gas, 50-digit mpmath).

Claims checked (T2 section numbers):
  Lemma 5.1   primitive form in (alpha, rho_k, u_k, p_k, A) (entry-wise, incl. Grueneisen term).
  Prop 5.2    eigenvalues {0, u_I^(n-1), u_k, u_k +- c_k}; diagonalisable off the resonance set;
              u_I = u_k (k >= 2, C1) is NOT a loss of hyperbolicity.
  Prop 5.3    resonance u_I = u_k +- c_k and u_k +- c_k = 0 => J not diagonalisable;
              u_I-eigenvectors blow up like 1/|c_k^2 - (u_k - u_I)^2| near resonance.
  Prop 5.4    u_I-field linearly degenerate for C1, C2, Cgas.
  Prop 5.5    Riemann invariants of the u_I-field (C1) and of the 0-field (all closures).
  Prop 7.1    alpha_k -> 0: eigenvalues independent of alpha, J bounded, eigenvector conditioning.
"""
import random
import sympy as sp
import mpmath as mp
from t2_model import NPhaseBN, Numeric, Report, nullspace, sg_state, SG_PARAMS

mp.mp.dps = 50
R = Report("t2_eigen")
random.seed(11)
TOL_EIG = mp.mpf("1e-25")


def rand_state(n, u=None, alphas=None):
    alphas = alphas or [random.uniform(0.05, 0.9 / (n - 1)) for _ in range(n - 1)]
    rhos = [random.uniform(600, 900)] + [random.uniform(1, 60) for _ in range(n - 1)]
    p0 = random.uniform(1e6, 1.6e7)
    ps = [p0 * random.uniform(0.9, 1.1) for _ in range(n)]
    us = u or [random.uniform(-20, 20) for _ in range(n)]
    return alphas, rhos, us, ps


def extras(M):
    """Invariant candidates as sympy expressions in W."""
    n = M.n
    ex = {}
    h = [M.e[k] + M.p[k] / M.rho[k] for k in range(n)]
    for k in range(n):
        ex[f"s{k+1}"] = M.s[k]
        ex[f"AMU{k+1}"] = M.A * M.m[k] * M.u[k]
        ex[f"H{k+1}"] = h[k] + M.u[k]**2 / 2
    for l in range(2, n + 1):
        ex[f"alpha{l}"] = M.alpha[l - 1]
    ex["A"] = M.A
    ex["uI"] = M.uI
    if M.closure == "C1":
        u1 = M.u[0]
        for k in range(1, n):
            ex[f"j{k+1}"] = M.m[k] * (M.u[k] - u1)
            ex[f"hrel{k+1}"] = h[k] + (M.u[k] - u1)**2 / 2
        ex["mixmom"] = sum(M.alpha[k] * M.p[k] for k in range(n)) + \
            sum(M.m[k] * (M.u[k] - u1)**2 for k in range(1, n))
        ex["u1"] = u1
    return ex


def mult_nullity(Jm, lam, scale):
    null, sv = nullspace(Jm - lam * mp.eye(Jm.rows), TOL_EIG * scale)
    return null, sv


def primitive_check(M, num, Wv):
    """Compare Q^{-1} J Q transformed to (alpha, rho, u, p, A) with the closed form of Lemma 5.1."""
    n, N = M.n, M.N
    J = num.J(Wv)
    Q = num.Q(Wv)
    JW = mp.inverse(Q) * J * Q                 # in (alpha, rho, u, e, A)
    # transform e -> p
    Tm = mp.eye(N)
    subs = dict(zip(M.W, Wv))
    pr, pe, cc, Gam = [], [], [], []
    for k in range(n):
        dpr = mp.mpf(sp.N(sp.diff(M.p[k], M.rho[k]).subs(subs), 60))
        dpe = mp.mpf(sp.N(sp.diff(M.p[k], M.e[k]).subs(subs), 60))
        i = M.iU(k, 0)
        Tm[i + 2, i] = dpr
        Tm[i + 2, i + 2] = dpe
        pr.append(dpr); pe.append(dpe)
    JP = Tm * JW * mp.inverse(Tm)
    # closed form
    C = mp.zeros(N, N)
    uI = num.uI(Wv)
    al = [1 - sum(Wv[:n - 1])] + list(Wv[:n - 1])
    A = Wv[-1]
    for l in range(2, n + 1):
        C[l - 2, l - 2] = uI
    for k in range(n):
        rho, u = Wv[M.iU(k, 0)], Wv[M.iU(k, 1)]
        p = num.pk(k, Wv)
        c2 = pr[k] + p / rho**2 * pe[k]
        G = pe[k] / rho
        i = M.iU(k, 0)
        C[i, i] = u; C[i, i + 1] = rho; C[i, N - 1] = rho * u / A
        C[i + 1, i + 1] = u; C[i + 1, i + 2] = 1 / rho
        C[i + 2, i + 1] = rho * c2; C[i + 2, i + 2] = u; C[i + 2, N - 1] = rho * c2 * u / A
        for l in range(2, n + 1):
            dak = 1 if k + 1 == l else (-1 if k == 0 else 0)
            Ptkl = mp.mpf(sp.N(sp.sympify(M.Pt[k][l - 2]).subs(subs), 60))
            Fk = p * dak - Ptkl
            C[i, l - 2] = rho / al[k] * (u - uI) * dak
            C[i + 1, l - 2] = Fk / (al[k] * rho)
            C[i + 2, l - 2] = rho * c2 * (u - uI) / al[k] * dak - G * (u - uI) * Fk / al[k]
    err = max(abs(JP[i, j] - C[i, j]) / (1 + abs(C[i, j])) for i in range(N) for j in range(N))
    return err


cases = [(2, "C1"), (2, "C2"), (3, "C1"), (3, "C2"), (3, "Cgas")]
for n, clo in cases:
    M = NPhaseBN(n, clo, eos="sg")
    ex = extras(M)
    num = Numeric(M, ex)
    for trial in range(3):
        a, r, u, p = rand_state(n)
        Wv = sg_state(M, a, r, u, p)
        J = num.J(Wv)
        scale = mp.mnorm(J, 1)
        # Lemma 5.1
        err = primitive_check(M, num, Wv)
        R.check(err < mp.mpf("1e-30"), f"n={n} {clo} #{trial}: primitive form (Lemma 5.1) matches, err={mp.nstr(err, 3)}")
        # eigenvalues
        ev = sorted([x.real for x in mp.eig(J, left=False, right=False)])
        th = num.theory_eigs(Wv)
        d = max(abs(x - y) for x, y in zip(ev, th)) / scale
        R.check(d < mp.mpf("1e-20"), f"n={n} {clo} #{trial}: eigenvalues = {{0, u_I^(n-1), u_k, u_k+-c_k}} (rel err {mp.nstr(d, 3)})")
        # diagonalisability: geometric = algebraic multiplicity for each distinct eigenvalue
        distinct = []
        for x in th:
            if not any(abs(x - y) < mp.mpf("1e-30") * scale for y in distinct):
                distinct.append(x)
        okd = True
        for lam in distinct:
            alg = sum(1 for x in th if abs(x - lam) < mp.mpf("1e-30") * scale)
            null, _ = mult_nullity(J, lam, scale)
            okd &= (len(null) == alg)
        R.check(okd, f"n={n} {clo} #{trial}: diagonalisable (geometric = algebraic multiplicities)")
        # LD of u_I field
        nullI, _ = mult_nullity(J, num.uI(Wv), scale)
        g = num.grad_q("uI", Wv)
        ld = max(abs((g * r)[0]) for r in nullI)
        R.check(ld < mp.mpf("1e-30"), f"n={n} {clo} #{trial}: u_I-field linearly degenerate (max |grad u_I . r| = {mp.nstr(ld, 3)})")
        # Riemann invariants of the 0-field (A-field)
        null0, _ = mult_nullity(J, 0, scale)
        names0 = [f"alpha{l}" for l in range(2, n + 1)] + [f"{x}{k+1}" for k in range(n) for x in ("AMU", "H", "s")]
        G0 = [num.grad_q(nm, Wv) for nm in names0]
        orth = max(abs((gr * r)[0]) / (mp.norm(gr) + 1e-300) for gr in G0 for r in null0)
        rank = sum(1 for s in mp.svd_r(mp.matrix([[gr[0, j] for j in range(M.N)] for gr in G0]), compute_uv=False) if s > mp.mpf("1e-30"))
        R.check(len(null0) == 1 and orth < mp.mpf("1e-30") and rank == 4 * n - 1,
                f"n={n} {clo} #{trial}: 0-field invariants alpha_l, A m_k u_k, h_k+u_k^2/2, s_k (4n-1 independent)")
        if clo == "C1":
            namesI = ["A", "u1", "mixmom"] + [f"{x}{k+1}" for k in range(1, n) for x in ("s", "j", "hrel")]
            GI = [num.grad_q(nm, Wv) for nm in namesI]
            orth = max(abs((gr * r)[0]) / (mp.norm(gr) + 1e-300) for gr in GI for r in nullI)
            rank = sum(1 for s in mp.svd_r(mp.matrix([[gr[0, j] for j in range(M.N)] for gr in GI]), compute_uv=False) if s > mp.mpf("1e-30"))
            R.check(len(nullI) == n and orth < mp.mpf("1e-30") and rank == 3 * n,
                    f"n={n} C1 #{trial}: u_I-field Riemann invariants (A, u_1, mixture momentum, s_k, m_k(u_k-u_1), h_k+(u_k-u_1)^2/2), 3n independent")

# ---- coincidence u_2 = u_1 under C1 is not resonance
M = NPhaseBN(2, "C1", eos="sg"); num = Numeric(M)
a, r, u, p = rand_state(2, u=[3.0, 3.0])
Wv = sg_state(M, a, r, u, p); J = num.J(Wv); scale = mp.mnorm(J, 1)
null, _ = mult_nullity(J, num.uI(Wv), scale)
R.check(len(null) == 3, "n=2 C1, u_2 = u_1: eigenvalue u_I has multiplicity 3 and 3 eigenvectors (no resonance)")

# ---- resonance u_I = u_2 - c_2 (C1) and sonic point u_2 - c_2 = 0
for kind in ["uI", "sonic"]:
    a, r, u, p = rand_state(2, u=[5.0, 0.0])
    Wv = sg_state(M, a, r, u, p)
    c2 = num.c(1, Wv)
    Wv[M.iU(1, 1)] = (Wv[M.iU(0, 1)] + c2) if kind == "uI" else c2
    J = num.J(Wv); scale = mp.mnorm(J, 1)
    lam = num.uI(Wv) if kind == "uI" else mp.mpf(0)
    alg = sum(1 for x in num.theory_eigs(Wv) if abs(x - lam) < mp.mpf("1e-30") * scale)
    null, _ = nullspace(J - lam * mp.eye(J.rows), mp.mpf("1e-35") * scale)
    R.check(alg == (3 if kind == "uI" else 2) and len(null) == alg - 1,
            f"n=2 C1 resonance '{kind}': algebraic mult {alg}, geometric {len(null)} -> not diagonalisable")

# ---- near resonance: u_I eigenvector of steam block grows like 1/(c^2-d^2)
a, r, u, p = rand_state(2, u=[5.0, 5.0])
growth = []
for j in range(2, 8):
    eps = mp.mpf(10) ** (-j)
    Wv = sg_state(M, a, r, u, p)
    c2 = num.c(1, Wv)
    Wv[M.iU(1, 1)] = Wv[M.iU(0, 1)] + c2 * (1 - eps)
    J = num.J(Wv); scale = mp.mnorm(J, 1)
    null, _ = mult_nullity(J, num.uI(Wv), scale)
    # null space = span{liquid contact (alpha comp 0), alpha-wave}; the orthonormal basis vector
    # with the largest alpha component has |r_alpha| ~ |c^2-d^2|, i.e. |r|/|r_alpha| ~ 1/eps
    best = max(abs(v[0]) for v in null)
    v = [vv for vv in null if abs(vv[0]) == best][0]
    growth.append((j, mp.log10(mp.norm(v) / abs(v[0]))))
slope = (growth[-1][1] - growth[0][1]) / (growth[-1][0] - growth[0][0])
R.check(abs(slope - 1) < 0.05, f"near resonance |u_2-u_1| -> c_2: |r|/|r_alpha| ~ eps^-1 (slope {mp.nstr(slope, 4)})")

# ---- vanishing phase alpha_3 -> 0 (n = 3, C1 and C2)
for clo in ["C1", "C2"]:
    M3 = NPhaseBN(3, clo, eos="sg"); num3 = Numeric(M3)
    a, r, u, p = rand_state(3)
    norms, conds, ok_ev = [], [], True
    for j in range(2, 13, 2):
        a3 = mp.mpf(10) ** (-j)
        Wv = sg_state(M3, [a[0], a3], r, u, p)
        J = num3.J(Wv)
        ev = sorted([x.real for x in mp.eig(J, left=False, right=False)])
        th = num3.theory_eigs(Wv)
        ok_ev &= max(abs(x - y) for x, y in zip(ev, th)) / mp.mnorm(J, 1) < mp.mpf("1e-20")
        norms.append(mp.mnorm(J, 1))
        E, Rm = mp.eig(J)
        for c in range(Rm.cols):
            nc = mp.norm(Rm.column(c))
            for i in range(Rm.rows):
                Rm[i, c] /= nc
        conds.append((j, mp.log10(mp.mnorm(Rm, 1) * mp.mnorm(mp.inverse(Rm), 1))))
    R.check(ok_ev, f"n=3 {clo}: eigenvalues independent of alpha_3 in [1e-12, 1e-2]")
    R.check(max(norms) / min(norms) < 10, f"n=3 {clo}: ||J|| bounded as alpha_3 -> 0 (max/min = {mp.nstr(max(norms)/min(norms), 4)})")
    sl = (conds[-1][1] - conds[0][1]) / (conds[-1][0] - conds[0][0])
    print(f"INFO n=3 {clo}: log10 cond(R) vs -log10 alpha_3: " +
          ", ".join(f"({j},{mp.nstr(c, 3)})" for j, c in conds) + f"; slope {mp.nstr(sl, 3)}")
    R.check(abs(sl) < mp.mpf("0.1"), f"n=3 {clo}: conservative-variable eigenvector conditioning bounded as alpha_3 -> 0 (slope {mp.nstr(sl, 3)})")

R.finish()

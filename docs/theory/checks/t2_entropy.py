"""T2 checks: entropy neutrality of the nonconservative products, mixture conservation,
n = 1 consistency, uniqueness of the interfacial-pressure matrix given u_I.

Claims checked (T2 section numbers):
  Prop 1.2   wall term alpha_k p_k A' is entropy neutral; alternatives are not.
  Lemma 2.1 / Prop 2.3  entropy identity  eta'(q) J(q) = F'(q)  for C1, C2, Cgas (generic EOS).
  Prop 2.3   uniqueness of Pt given u_I = sum beta_k u_k (velocity-independent Pt).
  Prop 2.2   mixture mass/momentum/energy conservation of B(q).
  Remark 1.4 n = 1 reduces to quasi-1D Euler.
Negative controls: interfacial pressure p_liquid on gases, Saurel-Abgrall-type (u_I, P_I) pair,
alternative wall-pressure distributions -- all must violate the entropy identity.
"""
import random
import sympy as sp
from t2_model import NPhaseBN, Report, is_zero

R = Report("t2_entropy")


def entropy_identity(model):
    y = model.eta_q()
    Wv = sp.Matrix(model.W)
    etaW = sp.Matrix([model.eta]).jacobian(Wv)
    FW = sp.Matrix([model.Feta]).jacobian(Wv)
    ok_grad = all(is_zero(x) for x in (y * model.Q - etaW))
    resid = y * model.fW + y * model.B * model.Q - FW
    ok = all(is_zero(x) for x in resid)
    return ok_grad, ok


# 1. entropy identity, generic EOS
for n, closures in [(1, ["C1"]), (2, ["C1", "C2"]), (3, ["C1", "C2", "Cgas"])]:
    for c in closures:
        M = NPhaseBN(n, c, eos="generic")
        ok_grad, ok = entropy_identity(M)
        R.check(ok_grad, f"n={n} {c}: closed-form eta'(q) equals d eta/dq (generic EOS)")
        R.check(ok, f"n={n} {c}: eta'(q)(df/dq + B) = F'(q)  [entropy-neutral NC products incl. A'] (generic EOS)")

# 2. negative controls
for c in ["BAD_pliq", "BAD_SA"]:
    M = NPhaseBN(2, c, eos="generic")
    R.expect_fail(entropy_identity(M)[1], f"n=2 {c}: entropy identity")
for w in ["pI", "liquid"]:
    M = NPhaseBN(2, "C1", eos="generic", wall=w)
    R.expect_fail(entropy_identity(M)[1], f"n=2 C1 wall='{w}': entropy identity")

# 3. mixture conservation of B(q) (n = 3, all closures)
for c in ["C1", "C2", "Cgas"]:
    M = NPhaseBN(3, c, eos="generic")
    mass, mom, en = M.mixture_rows()
    ok = True
    for col in range(M.N):
        sm = sum(M.B[r, col] for r in mass)
        sq = sum(M.B[r, col] for r in mom)
        se = sum(M.B[r, col] for r in en)
        target = -sum(M.alpha[k] * M.p[k] for k in range(M.n)) if col == M.iA else 0
        ok &= is_zero(sm) and is_zero(sq - target) and is_zero(se)
    R.check(ok, f"n=3 {c}: sum_k B rows: mass 0, momentum -sum alpha_k p_k A' only, energy 0")

# 4. n = 1 is quasi-1D Euler
M = NPhaseBN(1, "C1", eos="generic")
rho, u, e, A = M.rho[0], M.u[0], M.e[0], M.A
p = M.p[0]
E = e + u**2 / 2
ok = all(is_zero(a - b) for a, b in zip(M.q, [A * rho, A * rho * u, A * rho * E, A]))
ok &= all(is_zero(a - b) for a, b in zip(M.f, [A * rho * u, A * (rho * u**2 + p), A * u * (rho * E + p), 0]))
Bref = sp.zeros(4, 4)
Bref[1, 3] = -p
ok &= all(is_zero(x) for x in (M.B - Bref))
R.check(ok, "n=1: q, f, B coincide with quasi-1D Euler (rho A, rho u A, rho E A, A), B[mom,A] = -p")

# 5. uniqueness of Pt given u_I (numerical states, exact rationals)
random.seed(7)


def uniqueness(n, closure):
    M = NPhaseBN(n, closure, eos="sg")
    # unknown Pt (n x (n-1)), independent of velocities
    X = sp.symbols(f"x0:{n * (n - 1)}")
    Pt = [[X[k * (n - 1) + j] for j in range(n - 1)] for k in range(n)]
    # random thermodynamic state
    subs = {}
    for l in M.a_ind:
        subs[l] = sp.Rational(random.randint(5, 20), 100)
    for k in range(n):
        subs[M.rho[k]] = sp.Rational(random.randint(1, 900), 1) if k == 0 else sp.Rational(random.randint(1, 50), 1)
        subs[M.e[k]] = sp.Rational(random.randint(3, 30), 1) * 10**5 if k == 0 else sp.Rational(random.randint(25, 40), 1) * 10**5
    eqs = []
    T = [sp.nsimplify(Tk.subs(subs)) for Tk in M.T]
    pk = [sp.nsimplify(x.subs(subs)) for x in M.p]
    beta = [sp.nsimplify(sp.sympify(b).subs(subs)) for b in M.beta]
    for trial in range(n + 2):
        uu = [sp.Rational(random.randint(-50, 50), 7) for _ in range(n)]
        uI = sum(b * x for b, x in zip(beta, uu))
        for l in range(2, n + 1):          # gradient direction: d alpha_l = 1, others 0 (alpha_1 adjusts)
            da = [0] * n
            da[l - 1] = 1
            da[0] = -1
            Mk = [Pt[k][l - 2] for k in range(n)]
            prod = sum((uu[k] - uI) / T[k] * (pk[k] * da[k] - Mk[k]) for k in range(n))
            eqs.append(prod)
            if trial == 0:
                eqs.append(sum(Mk))           # mixture momentum conservation
    sol = sp.linsolve(eqs, X)
    sols = list(sol)
    if len(sols) != 1 or any(s.free_symbols for s in sols[0]):
        return False
    Pt_ref = [[sp.nsimplify(sp.sympify(M.Pt[k][j]).subs(subs)) for j in range(n - 1)] for k in range(n)]
    return all(sp.simplify(sols[0][k * (n - 1) + j] - Pt_ref[k][j]) == 0 for k in range(n) for j in range(n - 1))


for n, c in [(2, "C1"), (2, "C2"), (3, "C1"), (3, "C2"), (3, "Cgas"), (4, "C1")]:
    R.check(uniqueness(n, c), f"n={n} {c}: entropy neutrality + momentum conservation determine Pt uniquely and = formula")

R.finish()

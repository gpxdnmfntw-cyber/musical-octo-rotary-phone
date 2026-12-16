"""T6 checks: pointwise junction conditions (Section 3 of the chapter), area jumps, plenum coupling.

 J1  two equal pipes: the junction solver is the identity on a continuous state
 J2  two pipes with an area change: the star states satisfy the nozzle (0-field) invariants
 J3  random subsonic 3- and 4-pipe junctions: mass/energy balance to round-off, entropy production >= 0
 J4  linearisation at rest: scattering matrix S = 2*1*a^T - I, A-orthogonal reflection
 J5  primitive linear path at an area jump: K = (1-r)^3/(1+r)  (entropy-violating for a contraction)
 J6  Borda-Carnot: K = (1-r)^2 >= 0
 J7  rest plenum coupled by a plain Riemann problem: pressure drop rho*c*u instead of rho*u^2/2
 J8  equal stagnation enthalpy in all pipes does not admit the hot/cold rest state
 J11 negative loss coefficient on one port: admissibility is a condition on the node, not on each K_i
 (J9, J10: t6_areajump.py)
"""
import numpy as np
import sympy as sp
from t6_common import check, finish, Euler, junction_equations, solve_junction, newton, fd_jacobian

eu = Euler(1.4)
rng = np.random.default_rng(6)

# ---------------------------------------------------------------- J1
w = np.array([[1.1, -0.2, 0.9], [1.1, 0.2, 0.9]])
ws, pJ, HJ, r = solve_junction(eu, w, np.array([1.0, 1.0]))
check("J1 identity on a continuous state (P=2, equal areas)", np.max(np.abs(ws - w)) < 1e-11, "max diff %.1e" % np.max(np.abs(ws - w)))

# ---------------------------------------------------------------- J2
A = np.array([1.0, 0.55])
w = np.array([[1.2, -0.15, 1.0], [1.15, 0.31, 0.95]])
ws, pJ, HJ, r = solve_junction(eu, w, A)
md = A * ws[:, 0] * ws[:, 1]
H = eu.h(ws[:, 0], ws[:, 2]) + 0.5 * ws[:, 1] ** 2
s = eu.entropy(ws[:, 0], ws[:, 2])
d = max(abs(md.sum()), abs(H[0] - H[1]), abs(s[0] - s[1]))
check("J2 area change P=2: mass flow, total enthalpy, entropy continuous (0-field invariants)", d < 1e-11, "max defect %.1e" % d)

# ---------------------------------------------------------------- J3
worst_m = worst_e = 0.0
min_prod = np.inf
nconv = ntot = 0
min_prod_K = np.inf
for trial in range(400):
    P = 3 if trial % 2 == 0 else 4
    A = rng.uniform(0.3, 1.5, P)
    w = np.stack([rng.uniform(0.6, 1.6, P), rng.uniform(-0.35, 0.35, P), 1.0 + rng.uniform(-0.12, 0.12, P)], axis=1)
    for K in (None, rng.uniform(0.0, 2.0, P)):
        ntot += 1
        with np.errstate(invalid="ignore"):
            ws, pJ, HJ, r = solve_junction(eu, w, A, K)
        if not (r < 1e-11):
            continue
        nconv += 1
        md = A * ws[:, 0] * ws[:, 1]
        H = eu.h(ws[:, 0], ws[:, 2]) + 0.5 * ws[:, 1] ** 2
        prod = np.sum(md * eu.entropy(ws[:, 0], ws[:, 2]))
        scale = np.sum(np.abs(md))
        worst_m = max(worst_m, abs(md.sum()) / scale)
        worst_e = max(worst_e, abs((md * H).sum()) / scale / np.mean(H))
        if K is None:
            min_prod = min(min_prod, prod / scale)
        else:
            min_prod_K = min(min_prod_K, prod / scale)
check("J3 junction solver converges on random subsonic states", nconv > 0.7 * ntot, "%d of %d converged (undamped Newton with a difference Jacobian; failures: iterates crossing a flow reversal)" % (nconv, ntot))
check("J3 mass and energy balance to round-off", worst_m < 1e-11 and worst_e < 1e-11, "mass %.1e energy %.1e" % (worst_m, worst_e))
check("J3 entropy production >= 0 (K=0: mixing only; converged states only)", min_prod > -1e-11, "min %.2e" % min_prod)
check("J3 entropy production >= 0 with loss coefficients K_i in [0,2]", min_prod_K > -1e-12, "min %.2e" % min_prod_K)

# single inflow, K=0: production must vanish (isentropic split); two inflows of different entropy: > 0
A = np.array([1.0, 0.7, 0.5])
w = np.array([[1.0, -0.3, 1.0], [1.0, 0.2, 1.0], [1.0, 0.2, 1.0]])
ws, pJ, HJ, r = solve_junction(eu, w, A)
md = A * ws[:, 0] * ws[:, 1]
prod1 = np.sum(md * eu.entropy(ws[:, 0], ws[:, 2])) / np.sum(np.abs(md))
check("J3 one inflow, K=0: zero entropy production (entropy-preserving split)", abs(prod1) < 1e-12 and (md[0] < 0 < md[1]), "%.1e" % prod1)
w = np.array([[1.0, -0.3, 1.0], [0.6, -0.2, 1.0], [0.8, 0.3, 1.0]])
ws, pJ, HJ, r = solve_junction(eu, w, A)
md = A * ws[:, 0] * ws[:, 1]
prod2 = np.sum(md * eu.entropy(ws[:, 0], ws[:, 2])) / np.sum(np.abs(md))
check("J3 two inflows of different temperature, K=0: strictly positive (mixing) production", prod2 > 1e-4 and md[0] < 0 and md[1] < 0, "%.3e" % prod2)

# ---------------------------------------------------------------- J4
A = np.array([1.0, 0.6, 0.8])
rho0, p0 = 1.3, 1.0
c0 = np.sqrt(eu.g * p0 / rho0)
a = A / A.sum()
S = 2 * np.outer(np.ones(3), a) - np.eye(3)
W = np.diag(A)
check("J4 scattering matrix is an A-orthogonal reflection: S^T W S = W, S^2 = I",
      np.max(np.abs(S.T @ W @ S - W)) < 1e-14 and np.max(np.abs(S @ S - np.eye(3))) < 1e-14)
errs = []
for eps in (1e-3, 1e-4):
    dp = eps * np.array([1.0, -0.4, 0.3])
    du = eps * np.array([0.2, 0.5, -0.7])
    w = np.stack([rho0 * (1 + dp / (eu.g * p0)), du, p0 + dp], axis=1)       # isentropic perturbation
    ws, pJ, HJ, r = solve_junction(eu, w, A)
    wm = dp - rho0 * c0 * du                                                  # outgoing (towards node) amplitudes
    wp = (ws[:, 2] - p0) + rho0 * c0 * ws[:, 1]                               # incoming (into pipes) amplitudes
    errs.append(np.max(np.abs(wp - S @ wm)) / eps)
check("J4 nonlinear junction solver linearises to S (error O(eps))", errs[0] < 2e-2 and errs[1] < errs[0] / 5, "rel. err %.1e, %.1e" % tuple(errs))
check("J4 transmission 2A_j/sum(A), reflection 2A_i/sum(A)-1", abs(S[1, 0] - 2 * A[0] / A.sum()) < 1e-15 and abs(S[0, 0] - (2 * A[0] / A.sum() - 1)) < 1e-15)

# ---------------------------------------------------------------- J5, J6 (incompressible limit, symbolic)
r_, u1, rho, p1, p2 = sp.symbols("r u1 rho p1 p2", positive=True)
A1, A2 = r_, sp.Integer(1)                    # r = A1/A2
u2 = r_ * u1
ideal = sp.Rational(1, 2) * rho * (u1 ** 2 - u2 ** 2)                 # p2-p1 without loss


def K_of(pw):
    sol = sp.solve(sp.Eq(A2 * (rho * u2 ** 2 + p2) - A1 * (rho * u1 ** 2 + p1), pw * (A2 - A1)), p2)[0]
    return sp.simplify((ideal - (sol - p1)) / (sp.Rational(1, 2) * rho * u1 ** 2))


K_lin = K_of((p1 + p2) / 2)
K_bc = K_of(p1)
check("J5 primitive linear path at an area jump: K = (1-r)^3/(1+r)", sp.simplify(K_lin - (1 - r_) ** 3 / (1 + r_)) == 0, str(sp.factor(K_lin)))
check("J6 Borda-Carnot (wall pressure = upstream pressure): K = (1-r)^2", sp.simplify(K_bc - (1 - r_) ** 2) == 0, str(sp.factor(K_bc)))
check("J5 linear-path K is negative for a contraction (r>1), e.g. r=2: K=-1/3", K_lin.subs(r_, 2) == sp.Rational(-1, 3))


# compressible confirmation: stationary jump with mass, energy and momentum A(rho u^2+p) jump = pw*(A2-A1)
def area_jump(r, M1, wall):
    A1, A2 = r, 1.0
    w1 = np.array([1.0, M1 * np.sqrt(1.4), 1.0])
    H1 = eu.h(w1[0], w1[2]) + 0.5 * w1[1] ** 2

    def f(x):
        rho2, u2, p2 = x
        pw = 0.5 * (w1[2] + p2) if wall == "lin" else w1[2]
        return np.array([A2 * rho2 * u2 - A1 * w1[0] * w1[1],
                         eu.h(rho2, p2) + 0.5 * u2 ** 2 - H1,
                         A2 * (rho2 * u2 ** 2 + p2) - A1 * (w1[0] * w1[1] ** 2 + w1[2]) - pw * (A2 - A1)])
    x, hist = newton(f, np.array([1.0, w1[1] * r, 1.0]), tol=1e-14)
    w2 = x
    ds = eu.entropy(w2[0], w2[2]) - eu.entropy(w1[0], w1[2])
    Keff = (eu.p0(w1) - eu.p0(w2)) / (0.5 * w1[0] * w1[1] ** 2)
    return ds, Keff


ok = True
info = []
for r in (0.5, 2.0):
    ds, Keff = area_jump(r, 0.02, "lin")
    Kth = (1 - r) ** 3 / (1 + r)
    ok &= abs(Keff - Kth) < 2e-3 and np.sign(ds) == np.sign(Kth)
    info.append("r=%.1f: K=%.4f (theory %.4f), ds=%.2e" % (r, Keff, Kth, ds))
check("J5 compressible ideal gas, M=0.02: same K; entropy DEcreases through a contraction", ok, "; ".join(info))
ok = True
info = []
for r in (0.5, 0.25):
    for M1 in (0.02, 0.3):
        ds, Keff = area_jump(r, M1, "bc")
        ok &= ds > 0
        info.append("r=%.2f M=%.2f: K=%.4f ds=%.2e" % (r, M1, Keff, ds))
check("J6 compressible Borda-Carnot expansion: entropy increases", ok, "; ".join(info))

# ---------------------------------------------------------------- J7
g = eu.g
pJ_, rhoJ = 1.0, 1.0
cJ = np.sqrt(g * pJ_ / rhoJ)
hJ = eu.h(rhoJ, pJ_)
rows = []
for M in (0.1, 0.01, 0.001):
    u = M * cJ
    # (i) rarefaction from the rest state:  u = 2 cJ/(g-1) (1-(p/pJ)^((g-1)/(2g)))
    p_r = pJ_ * (1 - (g - 1) * u / (2 * cJ)) ** (2 * g / (g - 1))
    # (ii) steady isentropic acceleration: u^2/2 = hJ (1-(p/pJ)^((g-1)/g))
    p_b = pJ_ * (1 - 0.5 * u * u / hJ) ** (g / (g - 1))
    rows.append(((pJ_ - p_r) / (rhoJ * cJ * u), (pJ_ - p_b) / (0.5 * rhoJ * u * u), (pJ_ - p_r) / (pJ_ - p_b) * M))
check("J7 rest plenum + plain Riemann problem: dp = rho c u (1+O(M)); Bernoulli: dp = rho u^2/2; ratio = 2/M",
      all(abs(a - 1) < 0.7 * M and abs(b - 1) < M and abs(c - 2) < 1.5 * M for (a, b, c), M in zip(rows, (0.1, 0.01, 0.001))),
      "ratio*M = " + ", ".join("%.4f" % x[2] for x in rows))

# ---------------------------------------------------------------- J8
# hot and cold streams merge (pipes 1,2 flow towards the node, pipe 3 away); p equal, steady state of the pipes
A = np.array([1.0, 0.6, 1.2])
w = np.array([[1.0, -0.20, 1.0], [0.7, -0.25, 1.0], [0.85, 0.25, 1.0]])
ws, pJ, HJ, r = solve_junction(eu, w, A)
md = A * ws[:, 0] * ws[:, 1]
check("J8 hot/cold merging flow: equal-stagnation-pressure conditions have a nearby subsonic solution",
      r < 1e-12 and np.max(np.abs(ws - w)) < 0.2 and md[0] < 0 and md[1] < 0, "max |w*-w| = %.3f" % np.max(np.abs(ws - w)))
# equal total enthalpy in the two inflow pipes needs |h_1-h_2| = |u_2^2-u_1^2|/2 < max c^2/2 (subsonic); entropy of an
# inflow pipe is fixed by the pipe (only the acoustic wave separates w* from w), and p*/p is bounded for subsonic states
h = eu.h(w[:, 0], w[:, 2])
c2 = eu.g * w[:, 2] / w[:, 0]
check("J8 'equal total enthalpy in all pipes' cannot hold for these two inflows with subsonic velocities",
      abs(h[0] - h[1]) > 0.5 * max(c2[0], c2[1]), "|h1-h2| = %.2f > max c^2/2 = %.2f" % (abs(h[0] - h[1]), 0.5 * max(c2[0], c2[1])))
with np.errstate(all="ignore"):
    wsH, a_, b_, rH = solve_junction(eu, w, A, mode="H")
bad = (not np.isfinite(rH)) or rH > 1e-8
check("J8 Newton on the equal-total-enthalpy conditions finds no admissible subsonic solution for this state", bad, "final residual %.1e" % rH)
# zero throughput: the direct junction (V=0) is singular (mixing-cup enthalpy undetermined), the volume node is not
A = np.array([1.0, 0.6, 0.8])
w = np.array([[1.0, 0.0, 1.0], [0.7, 0.0, 1.0], [1.3, 0.0, 1.0]])          # rest, equal pressure, hot/cold pipes
f0 = lambda x: junction_equations(eu, x[:3], x[3:6], w, x[6], x[7], A)
x = np.concatenate([np.zeros(3), np.ones(3), [1.0, 4.0]])
r0 = f0(x)
sv = np.linalg.svd(fd_jacobian(f0, x), compute_uv=False)
check("J8 hot/cold rest state satisfies the junction conditions exactly: u*=0, p*=p_J=p, any H_J", np.max(np.abs(r0)) == 0.0)
check("J8 direct junction at zero throughput: Jacobian singular (H_J undetermined)", sv[-1] < 1e-6 * sv[0] and sv[-2] > 1e-3 * sv[0],
      "singular values: smallest %.1e, next %.1e, largest %.1e" % (sv[-1], sv[-2], sv[0]))
f1 = lambda x: junction_equations(eu, x[:3], x[3:], w, 1.0, 4.0, A, node=True)
x = np.concatenate([np.zeros(3), np.ones(3)])
sv = np.linalg.svd(fd_jacobian(f1, x), compute_uv=False)
check("J8 volume node at zero throughput: star-state system regular", np.max(np.abs(f1(x))) == 0.0 and sv[-1] > 1e-3 * sv[0], "cond %.1e" % (sv[0] / sv[-1]))
# continuity of the junction fluxes across flow reversal (no switching parameter)
from t6_common import star_state
jmp = 0.0
for eps in (1e-6, 1e-9):
    fl = [eu.flux1(eu.cons(star_state(eu, np.array([sgn * eps]), np.array([1.0]), w[1:2], 4.0)[0])) for sgn in (-1, 1)]
    jmp = max(jmp, np.max(np.abs(fl[1] - fl[0])) / eps)
check("J8 fluxes f(q*) are Lipschitz across u*=0 although the star density jumps (hot pipe, cold node)", jmp < 20, "max |df|/|du*| = %.2f" % jmp)
# ---------------------------------------------------------------- J11
# A negative loss coefficient on ONE port (combining tee, ejector effect) is admissible iff the node's total
# production is non-negative.  Equal thermodynamic states in all pipes (no mixing production), low Mach number:
# T * production = sum_i K_i A_i rho |u_i*|^3 / 2  to leading order.
A3 = np.array([1.0, 0.5, 1.0])
w3 = np.array([[1.0, -0.06, 1.0], [1.0, -0.02, 1.0], [1.0, 0.07, 1.0]])        # ports 0, 1 flow into the node, port 2 out
rows = []
ok = True
for Kn in (np.array([0.3, -0.4, 0.2]), np.array([0.0, -0.4, 0.0005])):
    ws, pJ, HJ, r = solve_junction(eu, w3, A3, Kn)
    md = A3 * ws[:, 0] * ws[:, 1]
    prod = np.sum(md * eu.entropy(ws[:, 0], ws[:, 2]))
    D = 0.5 * np.sum(Kn * A3 * ws[:, 0] * np.abs(ws[:, 1]) ** 3)
    ok &= r < 1e-11 and md[0] < 0 and md[1] < 0 and md[2] > 0 and np.sign(prod) == np.sign(D) and abs(prod * eu.T(ws[0, 0], ws[0, 2]) / D - 1) < 0.02
    rows.append("K=%s: production %.3e, sum K A rho|u|^3/2T = %.3e" % (Kn, prod, D / eu.T(ws[0, 0], ws[0, 2])))
check("J11 a negative K on one port: node production has the sign of sum_i K_i A_i rho|u_i*|^3 (positive in the first case, negative in the second)",
      ok and prod < 0, "; ".join(rows))
finish()

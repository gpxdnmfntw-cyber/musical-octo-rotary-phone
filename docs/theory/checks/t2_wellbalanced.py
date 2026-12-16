"""T2 checks: steady states of the area term (well-balancing targets), stiffened gas, mpmath.

Claims checked (T2 section numbers):
  Prop 6.1 (a)  smooth moving steady states without relaxation: alpha_k const, each phase obeys the
                isentropic nozzle relations (A m_k u_k, h_k + u_k^2/2, s_k const) => J(q) q' = 0.
  Prop 6.1 (b)  rest states: u_k = 0, p_k = P uniform, alpha_k, rho_k (entropy) and A arbitrary
                => J(q) q' = 0 for every entropy-neutral closure (C1, C2, Cgas).
  Remark 6.2    a wall force not distributed as alpha_k p_k A' (e.g. all on the liquid) destroys (b).
"""
import random
import sympy as sp
import mpmath as mp
from t2_model import NPhaseBN, Numeric, Report, sg_state

mp.mp.dps = 50
R = Report("t2_wellbalanced")
random.seed(5)


def dpde(M, Wv, k):
    subs = dict(zip(M.W, Wv))
    pr = mp.mpf(sp.N(sp.diff(M.p[k], M.rho[k]).subs(subs), 60))
    pe = mp.mpf(sp.N(sp.diff(M.p[k], M.e[k]).subs(subs), 60))
    return pr, pe


def rand_W(M, moving):
    n = M.n
    alph = [random.uniform(0.05, 0.4) for _ in range(n - 1)]
    rhos = [random.uniform(600, 900)] + [random.uniform(2, 60) for _ in range(n - 1)]
    P = random.uniform(1e6, 1.5e7)
    ps = [P * (random.uniform(0.9, 1.1) if moving else 1) for _ in range(n)]
    us = [random.uniform(-30, 30) if moving else 0 for _ in range(n)]
    return sg_state(M, alph, rhos, us, ps, A=random.uniform(0.2, 2))


for n, clo in [(1, "C1"), (2, "C1"), (2, "C2"), (3, "C1"), (3, "C2"), (3, "Cgas")]:
    M = NPhaseBN(n, clo, eos="sg"); num = Numeric(M)
    for trial in range(2):
        # (a) moving steady state, alpha constant
        Wv = rand_W(M, True)
        J = num.J(Wv); Q = num.Q(Wv)
        dW = mp.zeros(M.N, 1)
        dA = mp.mpf(1)
        dW[M.N - 1] = dA
        A = Wv[-1]
        for k in range(n):
            i = M.iU(k, 0)
            rho, u, e = Wv[i], Wv[i + 1], Wv[i + 2]
            pr, pe = dpde(M, Wv, k)
            p = num.pk(k, Wv)
            c2 = pr + p / rho**2 * pe
            drho = -rho * u**2 * dA / (A * (u**2 - c2))
            du = -c2 * drho / (rho * u)
            de = p / rho**2 * drho
            dW[i], dW[i + 1], dW[i + 2] = drho, du, de
        dq = Q * dW
        res = mp.norm(J * dq) / (mp.mnorm(J, 1) * mp.norm(dq))
        R.check(res < mp.mpf("1e-40"), f"n={n} {clo} #{trial}: moving nozzle steady state (alpha const) is in ker J (rel {mp.nstr(res, 3)})")
        # (b) rest state with arbitrary alpha, rho, A profiles and uniform pressure
        Wv = rand_W(M, False)
        J = num.J(Wv); Q = num.Q(Wv)
        dW = mp.zeros(M.N, 1)
        for l in range(n - 1):
            dW[l] = random.uniform(-1, 1)
        for k in range(n):
            i = M.iU(k, 0)
            pr, pe = dpde(M, Wv, k)
            dW[i] = random.uniform(-1, 1) * Wv[i]
            dW[i + 2] = -pr * dW[i] / pe            # dp_k = 0
        dW[M.N - 1] = random.uniform(-1, 1)
        dq = Q * dW
        res = mp.norm(J * dq) / (mp.mnorm(J, 1) * mp.norm(dq))
        R.check(res < mp.mpf("1e-40"), f"n={n} {clo} #{trial}: rest state, uniform p, arbitrary alpha/rho/A in ker J (rel {mp.nstr(res, 3)})")

# negative control: wall force entirely on the liquid
M = NPhaseBN(2, "C1", eos="sg", wall="liquid"); num = Numeric(M)
Wv = rand_W(M, False)
J = num.J(Wv); Q = num.Q(Wv)
dW = mp.zeros(M.N, 1); dW[M.N - 1] = 1
dq = Q * dW
res = mp.norm(J * dq) / (mp.mnorm(J, 1) * mp.norm(dq))
R.expect_fail(res < mp.mpf("1e-40"), "n=2 wall force on liquid only: rest state with variable A in ker J")

R.finish()

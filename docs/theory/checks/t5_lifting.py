"""T5 check: r-weighted lifting operators.

Definition: on an element [ra,rb] with weight w(r)=r, the weighted lifting of the trace at the face
xi=+-1 is the l_w^pm in P_N with  int l_w^pm p r dr = p(+-1)  for all p in P_N   (Riesz representer in L^2_r).
Claims verified:
  (1) reproduction property (exact rational arithmetic for N<=6, float up to N=24);
  (2) l_w = M_w^{-1} M_0 l_0  (relation to the unweighted lifting of contract #1);
  (3) trace-constant ("norm") growth:  l_w(face) = sup_p p(face)^2/||p||^2_{L2_r}
        unweighted [-1,1]: (N+1)^2/2 ; weight r on [ra,rb], ra>0 : ~N^2 ; weight r on [0,R]: face r=0 ~ N^4,
        face r=R ~ N^2 ; hence the plain mapping with weighted lifting is penalised at the axis.
  (4) s=r^2 variable removes the weight: unweighted lifting in s is exactly the contract-#1 lifting.
"""
import numpy as np, sympy as sy
from numpy.polynomial import legendre as Lg
from t5_common import *


def legendre_gram(N, wf, xa, xb):
    xg, wg = Lg.leggauss(2 * N + 8)
    h = 0.5 * (xb - xa)
    x = 0.5 * (xa + xb) + h * xg
    V = Lg.legvander(xg, N)
    return h * (V.T * (wg * wf(x))) @ V


def trace_const(N, wf, xa, xb, side):
    G = legendre_gram(N, wf, xa, xb)
    v = Lg.legvander(np.array([float(side)]), N)[0]
    return v @ np.linalg.solve(G, v)


def main():
    # (1) exact rational check, N <= 6, element [1,3] weight r (h=1, r = 2+xi)
    xi = sy.symbols("xi")
    for N in range(1, 7):
        T = [sy.chebyshevt(j, xi) for j in range(N + 1)]
        Mw = sy.Matrix(N + 1, N + 1, lambda a, b: sy.integrate(T[a] * T[b] * (2 + xi), (xi, -1, 1)))
        for side in (+1, -1):
            e = sy.Matrix([t.subs(xi, side) for t in T])
            c = Mw.LUsolve(e)
            ell = sum(c[j] * T[j] for j in range(N + 1))
            ok = all(sy.simplify(sy.integrate(ell * T[b] * (2 + xi), (xi, -1, 1)) - T[b].subs(xi, side)) == 0
                     for b in range(N + 1))
            if not ok:
                break
        if not ok:
            break
    check("weighted lifting reproduces traces exactly (rational, N<=6, [1,3])", ok)

    # (1b) float, N<=24, several elements incl. axis element [0,1]
    worst = 0
    for (ra, rb) in [(0.0, 1.0), (0.9, 1.0), (1.0, 3.0), (0.4, 0.5)]:
        for N in range(1, 25):
            Mw, _ = elem_mats(N, ra, rb, lambda x: x, lambda x: 0 * x)
            M0, _ = elem_mats(N, ra, rb, lambda x: 1 + 0 * x, lambda x: 0 * x)
            for side in (+1, -1):
                v, _ = trace(N, side)
                lw = np.linalg.solve(Mw, v)
                l0 = np.linalg.solve(M0, v)
                # (2) relation
                rel = np.linalg.solve(Mw, M0 @ l0)
                worst = max(worst, np.abs(rel - lw).max() / max(1, np.abs(lw).max()))
                # property on random p
                p = np.random.default_rng(N).standard_normal(N + 1)
                lhs = lw @ Mw @ p
                worst = max(worst, abs(lhs - v @ p) / max(1, abs(v @ p)))
    check("reproduction property and l_w=M_w^-1 M_0 l_0 (float, N<=24)", worst < 1e-10, "%.1e" % worst)

    # unweighted constant (N+1)^2/2
    ok = all(abs(trace_const(N, lambda x: 1 + 0 * x, -1, 1, s) - (N + 1) ** 2 / 2) < 1e-9 * (N + 1) ** 2
             for N in range(1, 30) for s in (1, -1))
    check("unweighted trace constant = (N+1)^2/2", ok)

    # (3) growth exponents
    Ns = np.array([8, 12, 16, 24, 32, 48, 64])

    def slope(vals):
        return np.polyfit(np.log(Ns), np.log(vals), 1)[0]

    ax_axis = [trace_const(N, lambda x: x, 0.0, 1.0, -1) for N in Ns]
    ax_out = [trace_const(N, lambda x: x, 0.0, 1.0, +1) for N in Ns]
    thin = [trace_const(N, lambda x: x, 0.9, 1.0, -1) for N in Ns]
    # s variable: weight 1 on [0,1]  (trace const in xi-measure scaled by 1/h)
    sv = [trace_const(N, lambda x: 1 + 0 * x, 0.0, 1.0, -1) for N in Ns]
    print("fitted exponents  axis face (weight r): %.2f   outer face: %.2f   thin wall [0.9,1]: %.2f   s-variable: %.2f"
          % (slope(ax_axis), slope(ax_out), slope(thin), slope(sv)))
    check("axis face with weight r grows like N^4 (3.7<p<4.3)", 3.7 < slope(ax_axis) < 4.3)
    check("outer face with weight r grows like N^2 (1.8<p<2.3)", 1.8 < slope(ax_out) < 2.3)
    check("off-axis wall grows like N^2", 1.8 < slope(thin) < 2.3)
    check("s-variable (unweighted) grows like N^2", 1.8 < slope(sv) < 2.3)
    print("  at N=32: axis-face weighted %.3g vs unweighted-in-s %.3g (ratio %.1f)" % (ax_axis[4], sv[4], ax_axis[4] / sv[4]))
    check("axis-face weighted lifting >= 20x unweighted-in-s at N=32", ax_axis[4] / sv[4] > 20)
    # closed forms (Jacobi weights): weight (1+xi) on [-1,1] (r = R(1+xi)/2 on the axis element)
    #   K(-1) = (N+1)^2 (N+2)^2 / 8   (degenerate end),   K(+1) = (N+1)(N+2)/4
    # physical element [0,1], weight r: int p^2 r dr = (1/4) int p^2 (1+xi) dxi  =>  trace constant = 4 K_xi
    ok = all(abs(trace_const(N, lambda x: x, 0.0, 1.0, -1) - 4 * (N + 1) ** 2 * (N + 2) ** 2 / 8) < 1e-9 * (N + 1) ** 4
             and abs(trace_const(N, lambda x: x, 0.0, 1.0, +1) - 4 * (N + 1) * (N + 2) / 4) < 1e-9 * (N + 1) ** 2
             for N in range(1, 25))
    check("closed forms: K(axis)=(N+1)^2(N+2)^2/2, K(outer)=(N+1)(N+2) on [0,1], weight r", ok)
    ok = all(abs(trace_const(N, lambda x: 1 + 0 * x, 0.0, 1.0, +1) - (N + 1) ** 2) < 1e-9 * (N + 1) ** 2 for N in range(1, 25))
    check("s-variable on [0,1], weight 1: trace constant (N+1)^2", ok)
    # SIP penalty constant of the axis element: mu = 2 k N (N+1), independent of R
    ok = True
    for N in range(1, 13):
        for R in (0.3, 1.0, 4e-3):
            e = dict(N=N, xa=0.0, xb=R ** 2, C=lambda x: 0.5 + 0 * x, a=lambda x: 2 * 3.0 * x, form="s")
            ch = Chain([e], [])
            ok &= abs(ch.mu(e, +1) - 2 * 3.0 * N * (N + 1)) < 1e-8 * 6.0 * N * (N + 1)
    check("axis-element SIP trace constant mu_E = 2 k N (N+1) (independent of R)", ok)
    # P-form axis element, face at r=R (same norm-independent flux constant): mu_P = k N (N+1)
    ok = True
    for N in range(1, 13):
        for R in (0.3, 1.0, 4e-3):
            e = dict(N=N, xa=0.0, xb=R, C=lambda x: x, a=lambda x: 3.0 * x, form="r")
            ch = Chain([e], [])
            ok &= abs(ch.mu(e, +1) - 3.0 * N * (N + 1)) < 1e-8 * 3.0 * N * (N + 1)
    check("P-form axis element, face r=R: mu_P = k N (N+1)  (E is 2x larger at equal N)", ok)
    # trace constants at the common face r=R in the same norm int p^2 r dr (R=1): P (N+1)(N+2); E = 2 (N+1)^2
    okP = all(abs(trace_const(N, lambda x: x, 0.0, 1.0, +1) - (N + 1) * (N + 2)) < 1e-8 * (N + 1) ** 2 for N in range(1, 25))
    okE = all(abs(2 * trace_const(N, lambda x: 1 + 0 * x, 0.0, 1.0, +1) - 2 * (N + 1) ** 2) < 1e-8 * (N + 1) ** 2 for N in range(1, 25))
    check("face r=R, norm int p^2 r dr: K_P = (N+1)(N+2), K_E = 2(N+1)^2", okP and okE)
    finish()


if __name__ == "__main__":
    main()

"""Time-DG endpoint studies: y' = lambda y (Pade check) and y' = -y^2 (collocated vs padded nonlinearity)."""
import math
import sys
from fractions import Fraction

import numpy as np

import stdg1d as S


def series_exp_error_order(N):
    """Exact (rational) order of contact of the Pade (N,N+1) approximant with exp: first nonzero Taylor mismatch."""
    L, M = N, N + 1
    f = math.factorial
    p = [Fraction(f(L + M - j) * f(L), f(L + M) * f(j) * f(L - j)) for j in range(L + 1)]
    q = [Fraction(f(L + M - k) * f(M), f(L + M) * f(k) * f(M - k)) * (-1) ** k for k in range(M + 1)]
    K = L + M + 3
    # series of p/q: r_n = p_n - sum_{k>=1} q_k r_{n-k}   (q_0 = 1)
    r = []
    for n in range(K):
        pn = p[n] if n < len(p) else Fraction(0)
        r.append(pn - sum(q[k] * r[n - k] for k in range(1, min(n, M) + 1)))
    for n in range(K):
        if r[n] != Fraction(1, f(n)):
            return n - 1  # exact through z^(n-1)
    return K


def table_linear(out):
    out.append("| N | max abs diff DG-step vs Pade(N,N+1) at z=-1.3, 0.7i-2 | exact through z^k (rational check) | observed global order (T=1, lambda=-2) |")
    out.append("|---|---|---|---|")
    for N in range(1, 6):
        diffs = [abs(S.time_dg_step(N, z) - S.pade(N, N + 1, z)) for z in (-1.3, -2 + 0.0, 0.5)]
        k = series_exp_error_order(N)
        errs = []
        ms = (1, 2, 4, 8)
        for m in ms:
            z = -2.0 / m
            y = 1.0
            for _ in range(m):
                y = S.time_dg_step(N, z, y)
            errs.append(abs(y - math.exp(-2.0)))
        ords = [math.log2(errs[i] / errs[i + 1]) for i in range(3) if errs[i + 1] > 5e-14]
        out.append(f"| {N} | {max(diffs):.1e} | {k} (= 2N+1 = {2*N+1}) | " + ", ".join(f"{o:.2f}" for o in ords) + " |")


def table_nonlinear(out):
    out.append("| N | scheme | errors at 1,2,4,8,16 steps | observed orders |")
    out.append("|---|---|---|---|")
    for N in range(1, 6):
        for label, pad in (("CGL collocation", None), (f"padded, M={N+1} Gauss", N + 1)):
            errs = np.array([abs(S.time_dg_ode(N, lambda y: -y * y, lambda y: -2 * y, 1.0, 2.0, m, pad=pad) - 1 / 3)
                             for m in (1, 2, 4, 8, 16)])
            o = [np.log2(errs[i] / errs[i + 1]) for i in range(4) if errs[i + 1] > 5e-14]
            out.append(f"| {N} | {label} | " + ", ".join(f"{e:.1e}" for e in errs) + " | " + ", ".join(f"{x:.2f}" for x in o) + " |")


if __name__ == "__main__":
    out = []
    out.append("#### Linear ODE y' = lambda y: slab-end value equals Pade (N, N+1)\n")
    table_linear(out)
    out.append("\n#### Nonlinear ODE y' = -y^2, y(0)=1, T=2 (exact 1/3)\n")
    table_nonlinear(out)
    print("\n".join(out))

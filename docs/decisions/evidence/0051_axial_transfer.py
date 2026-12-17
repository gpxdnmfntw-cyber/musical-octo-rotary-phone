#!/usr/bin/env python3
"""Evidence for ADR 0051 (axial transfer between a heat structure and a fluid channel).

Checks, with exact Chebyshev integrals (no quadrature rule):
  E1  restriction R_N(a,b): coefficients on [-1,1] -> coefficients on the sub-interval [a,b];
  E2  conservative projection of the station heat flow onto a fluid element from nested
      structure elements of another degree: the element integral and all moments;
  E3  coincident partition and degree: the projection is the identity on the interpolant;
  E4  station measures are the integrals of the CGL cardinal functions (sum = element length);
  E5  a structure element that spans a fluid face with a jump of the fluid temperature:
      heat delivered per fluid element, compared with the nested partition.
Run: python3 docs/decisions/evidence/0051_axial_transfer.py   (needs numpy)
Prints the measured numbers; exits non-zero if an identity fails beyond 64 u.
"""
import sys
import numpy as np
from numpy.polynomial import chebyshev as C

U = np.finfo(float).eps
TOL = 64 * U
fails = 0


def check(name, value, bound=TOL):
    global fails
    ok = abs(value) <= bound
    fails += not ok
    print(f"{'PASS' if ok else 'FAIL'}  {name}: {value:.3e}")


def cint(k):  # int_{-1}^{1} T_k
    return 0.0 if k % 2 else 2.0 / (1.0 - k * k)


def gram(n, m):  # G[i,j] = int T_i T_j, i<=n, j<=m
    return np.array([[0.5 * (cint(i + j) + cint(abs(i - j))) for j in range(m + 1)]
                     for i in range(n + 1)])


def cgl(n):  # ascending
    return -np.cos(np.pi * np.arange(n + 1) / n)


def vander(n, x):
    return C.chebvander(x, n)


def restriction(n, a, b):
    """R: coefficients of p on [-1,1] -> coefficients of p(a + (b-a)(1+x)/2) in x."""
    x = cgl(n)
    return np.linalg.solve(vander(n, x), vander(n, a + (b - a) * (1 + x) / 2))


def weights(n):  # integrals of the CGL cardinal functions on [-1,1]
    return np.linalg.solve(vander(n, cgl(n)).T, np.array([cint(k) for k in range(n + 1)]))


def projection(nf, nw, cuts):
    """Blocks P_k: station values on sub-element k -> fluid coefficients, such that
    int_K (sum_k P_k q_k) v = sum_k int_k I_k(q_k) v for all v in P_nf(K)."""
    Gf = gram(nf, nf)
    blocks = []
    for a, b in zip(cuts[:-1], cuts[1:]):
        R = restriction(nf, a, b)                      # fluid basis seen from sub-element
        to_coeff = np.linalg.inv(vander(nw, cgl(nw)))  # station values -> coefficients
        load = (b - a) / 2 * R.T @ gram(nf, nw) @ to_coeff
        blocks.append(np.linalg.solve(Gf, load))
    return blocks


rng = np.random.default_rng(51)

# E1
for n, (a, b) in [(4, (-1.0, 0.25)), (8, (-0.3, 0.9)), (12, (0.5, 1.0))]:
    c = rng.standard_normal(n + 1)
    y = np.linspace(-1, 1, 41)
    err = np.max(np.abs(C.chebval(y, restriction(n, a, b) @ c)
                        - C.chebval(a + (b - a) * (1 + y) / 2, c)))
    check(f"E1 restriction N={n} [{a},{b}] max error", err, 1e3 * U)

# E2
for nf, nw, cuts in [(4, 2, [-1, 0, 1]), (4, 6, [-1, -0.2, 0.5, 1]), (6, 1, [-1, -0.5, 0, 0.5, 1])]:
    cuts = np.array(cuts, float)
    q = [rng.standard_normal(nw + 1) for _ in cuts[:-1]]
    P = projection(nf, nw, cuts)
    Q = sum(Pk @ qk for Pk, qk in zip(P, q))
    w = weights(nw)
    lhs = sum(Q[k] * cint(k) for k in range(nf + 1))
    rhs = sum((b - a) / 2 * w @ qk for a, b, qk in zip(cuts[:-1], cuts[1:], q))
    check(f"E2 N_f={nf} N_w={nw} {len(q)} sub-elements: int_K Q - sum l q (relative)",
          (lhs - rhs) / max(abs(rhs), 1.0))
    mom = gram(nf, nf) @ Q
    ref = np.zeros(nf + 1)
    for a, b, qk in zip(cuts[:-1], cuts[1:], q):
        ck = np.linalg.solve(vander(nw, cgl(nw)), qk)
        ref += (b - a) / 2 * restriction(nf, a, b).T @ gram(nf, nw) @ ck
    check(f"E2 N_f={nf} N_w={nw}: moments against T_0..T_N_f", np.max(np.abs(mom - ref)), 1e3 * U)

# E3
for n in (2, 4, 8):
    P = projection(n, n, np.array([-1.0, 1.0]))[0]
    check(f"E3 coincident N={n}: |P - (values->coefficients)|",
          np.max(np.abs(P - np.linalg.inv(vander(n, cgl(n))))), 1e4 * U)

# E4
for n in (1, 2, 4, 8):
    check(f"E4 N={n}: sum of station measures - 2", weights(n).sum() - 2.0)

# E5: fluid temperature 0 on [-1,0), 1 on [0,1]; wall at 2; q = T_w - T_f (h = 1).
print("E5 heat delivered to the fluid elements [-1,0] and [0,1]; exact 2 and 1")
for nw in (2, 4, 8):
    x = cgl(nw)
    q = np.where(x < 0, 2.0, 1.0)  # one structure element over both fluid elements
    c = np.linalg.solve(vander(nw, x), q)
    ci = C.chebint(c, lbnd=-1)
    left = C.chebval(0.0, ci)
    right = C.chebval(1.0, ci) - left
    fine = np.linspace(-1, 1, 2001)
    over = C.chebval(fine, c)
    print(f"      spanning, N_w={nw}: left {left:.6f} right {right:.6f} "
          f"(errors {left - 2:+.3e} {right - 1:+.3e}), interpolant range "
          f"[{over.min():.4f}, {over.max():.4f}]")
w = weights(4)
print(f"      nested,   N_w=4: left {0.5 * w.sum() * 2.0:.6f} right {0.5 * w.sum() * 1.0:.6f}")

print("failures:", fails)
sys.exit(1 if fails else 0)

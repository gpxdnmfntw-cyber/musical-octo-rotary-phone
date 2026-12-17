# SPDX-License-Identifier: MIT
"""Chebyshev utilities for the table builder (PLAN.md D15: Chebyshev throughout).

* Interpolation at Chebyshev-Gauss-Lobatto (CGL) points by the DCT-I (no least squares).
* Values and derivatives of 1D/2D Chebyshev series (numpy.polynomial.chebyshev).
* The two exact linear maps of T3 D10.1 that build the extension pieces:
  edge jets T_k^{(i)}(+-1) and the Chebyshev form of d^i / i! on [0, d_max].
* The septic and quintic smoothstep weights as Chebyshev series (T3 section 9).
"""
from __future__ import annotations

import math
from fractions import Fraction

import numpy as np
from numpy.polynomial import chebyshev as C
from scipy.fft import dct

# Smoothstep weights in t in [-1, 1] (exact rationals; review of #20 B2.2, T3 section 9).
W_QUINTIC = (Fraction(1, 2), Fraction(75, 128), Fraction(0), Fraction(-25, 256), Fraction(0), Fraction(3, 256))
W_SEPTIC = (Fraction(1, 2), Fraction(1225, 2048), Fraction(0), Fraction(-245, 2048), Fraction(0),
            Fraction(49, 2048), Fraction(0), Fraction(-5, 2048))


def cgl(n: int) -> np.ndarray:
    """CGL points x_j = cos(pi j / n), j = 0..n (descending, the DCT-I order)."""
    if n == 0:
        return np.zeros(1)
    return np.cos(np.pi * np.arange(n + 1) / n)


def interp1(f: np.ndarray, axis: int = 0) -> np.ndarray:
    """Chebyshev coefficients of the interpolant through values at cgl(n) along `axis` (DCT-I)."""
    f = np.asarray(f, dtype=float)
    n = f.shape[axis] - 1
    if n == 0:
        return f.copy()
    c = dct(f, type=1, axis=axis) / n
    sl = [slice(None)] * f.ndim
    sl[axis] = 0
    c[tuple(sl)] *= 0.5
    sl[axis] = n
    c[tuple(sl)] *= 0.5
    return c


def interp2(F: np.ndarray) -> np.ndarray:
    """c[i, j] of sum c_ij T_i(x) T_j(y) through F[i, j] = f(cgl_i, cgl_j)."""
    return interp1(interp1(F, axis=0), axis=1)


def der2(c: np.ndarray, mx: int, my: int) -> np.ndarray:
    d = c
    if mx:
        d = C.chebder(d, mx, axis=0) if d.shape[0] > mx else np.zeros((1, d.shape[1]))
    if my:
        d = C.chebder(d, my, axis=1) if d.shape[1] > my else np.zeros((d.shape[0], 1))
    return d


def val2(c: np.ndarray, x, y):
    return C.chebval2d(x, y, c)


def val1(c: np.ndarray, x, k: int = 0):
    if k:
        c = C.chebder(c, k) if len(c) > k else np.zeros(1)
    return C.chebval(x, c)


def tk_deriv_at_one(k: int, m: int) -> float:
    """T_k^{(m)}(1) = prod_{j<m} (k^2 - j^2) / (2j + 1)."""
    out = 1.0
    for j in range(m):
        out *= (k * k - j * j) / (2 * j + 1)
    return out


def edge_jet_matrix(n: int, side: int, r: int) -> np.ndarray:
    """E[i, k] = (d/dd)^i T_k at x = side, for the outward variable d = side (x - side) >= 0,
    i.e. side^i T_k^{(i)}(side) = side^i side^{k+i} T_k^{(i)}(1)."""
    E = np.empty((r + 1, n + 1))
    for i in range(r + 1):
        for k in range(n + 1):
            E[i, k] = tk_deriv_at_one(k, i) * float(side) ** (k + 2 * i)
    return E


def taylor_to_cheb(dmax: float, r: int) -> np.ndarray:
    """M[m, i] = Chebyshev coefficient m, in tau = 2 d / dmax - 1, of d^i / i! on d in [0, dmax].
    d = (dmax/2)(tau + 1); the Chebyshev coefficients of (tau + 1)^i are built exactly (dyadic
    rationals) by repeated multiplication with T_0 + T_1, using tau T_k = (T_{k+1} + T_{|k-1|})/2;
    the C++ reader (include/stdg/eos/table/table.hpp) uses the identical construction."""
    M = np.zeros((r + 1, r + 1))
    p = np.zeros(r + 1)
    p[0] = 1.0
    for i in range(r + 1):
        M[:, i] = p * ((0.5 * dmax) ** i / math.factorial(i))
        q = p.copy()  # times T_0
        for k in range(r):
            if p[k] == 0.0:
                continue
            q[k + 1] += 0.5 * p[k]
            q[abs(k - 1)] += 0.5 * p[k]
        p = q
    return M


def extension_map(n: int, side: int, dmax: float, r: int) -> np.ndarray:
    """(r+1) x (n+1) matrix: series coefficients on [-1,1] -> Chebyshev coefficients in tau of the
    order-r Taylor polynomial at x = side, on d in [0, dmax] (T3 D10.1)."""
    return taylor_to_cheb(dmax, r) @ edge_jet_matrix(n, side, r)


def weight_array(r: int) -> np.ndarray:
    if r == 3:
        return np.array([float(x) for x in W_SEPTIC])
    if r == 2:
        return np.array([float(x) for x in W_QUINTIC])
    raise ValueError("blend smoothness order must be 2 or 3")


def verify_weights() -> dict:
    """Exact-arithmetic check of the smoothstep series (end values, flatness, odd symmetry
    about 1/2, equality with the classical smoothstep polynomials). Returns a report dict."""
    import sympy as sp

    t = sp.symbols("t")
    rep = {}
    for name, coeffs, r, classical in (
            ("quintic", W_QUINTIC, 2, lambda s: 10 * s ** 3 - 15 * s ** 4 + 6 * s ** 5),
            ("septic", W_SEPTIC, 3, lambda s: 35 * s ** 4 - 84 * s ** 5 + 70 * s ** 6 - 20 * s ** 7)):
        W = sum(sp.Rational(c.numerator, c.denominator) * sp.chebyshevt(k, t) for k, c in enumerate(coeffs))
        W = sp.expand(W)
        ok = sp.simplify(W - sp.expand(classical((t + 1) / 2))) == 0
        ok &= W.subs(t, -1) == 0 and W.subs(t, 1) == 1
        ok &= sp.expand(W + W.subs(t, -t) - 1) == 0
        for m in range(1, r + 1):
            dm = sp.diff(W, t, m)
            ok &= dm.subs(t, -1) == 0 and dm.subs(t, 1) == 0
        rep[name] = bool(ok)
    return rep

# SPDX-License-Identifier: MIT
"""Truncated bivariate Taylor jets, vectorised over points.

A jet of order m at a point (x0, y0) stores the Taylor coefficients
    c[i, j] = d^{i+j} F / dx^i dy^j / (i! j!),   i + j <= m,
as numpy arrays (one entry per point). Arithmetic is exact truncated power-series
arithmetic, so derivatives of compositions, products, inverses and implicit
functions are exact up to rounding (no differencing). Used to transform IF97
derivatives between variable sets and to build the reference jets that the
surrogates are verified against.
"""
from __future__ import annotations

import math

import numpy as np


class Jet:
    __slots__ = ("c", "m")

    def __init__(self, c: np.ndarray, m: int):
        self.c = c  # shape (m+1, m+1, npts); entries with i+j > m are zero
        self.m = m

    # ---------------------------------------------------------------- constructors
    @staticmethod
    def zeros(m: int, n: int) -> "Jet":
        return Jet(np.zeros((m + 1, m + 1, n)), m)

    @staticmethod
    def const(v, m: int, n: int) -> "Jet":
        j = Jet.zeros(m, n)
        j.c[0, 0] = v
        return j

    @staticmethod
    def var(v0, which: int, m: int) -> "Jet":
        v0 = np.asarray(v0, dtype=float)
        j = Jet.zeros(m, v0.size)
        j.c[0, 0] = v0
        if m >= 1:
            if which == 0:
                j.c[1, 0] = 1.0
            else:
                j.c[0, 1] = 1.0
        return j

    @staticmethod
    def from_partials(d: dict, m: int) -> "Jet":
        """d[(i, j)] = partial derivative array; missing entries are zero."""
        n = np.asarray(d[(0, 0)]).size
        j = Jet.zeros(m, n)
        for (a, b), v in d.items():
            if a + b <= m:
                j.c[a, b] = np.asarray(v, dtype=float) / (math.factorial(a) * math.factorial(b))
        return j

    # ---------------------------------------------------------------- access
    @property
    def n(self) -> int:
        return self.c.shape[2]

    def val(self) -> np.ndarray:
        return self.c[0, 0]

    def d(self, i: int, j: int) -> np.ndarray:
        """Partial derivative d^{i+j}/dx^i dy^j."""
        return self.c[i, j] * (math.factorial(i) * math.factorial(j))

    def truncate(self, m: int) -> "Jet":
        out = Jet.zeros(m, self.n)
        k = min(m, self.m)
        for i in range(k + 1):
            for j in range(k + 1 - i):
                out.c[i, j] = self.c[i, j]
        return out

    def deriv(self, which: int) -> "Jet":
        """Jet of dF/dx (which=0) or dF/dy (which=1); order drops by one."""
        out = Jet.zeros(self.m - 1, self.n)
        for i in range(self.m):
            for j in range(self.m - i):
                if which == 0:
                    out.c[i, j] = (i + 1) * self.c[i + 1, j]
                else:
                    out.c[i, j] = (j + 1) * self.c[i, j + 1]
        return out

    # ---------------------------------------------------------------- arithmetic
    def _coerce(self, o):
        if isinstance(o, Jet):
            if o.m != self.m:
                m = min(o.m, self.m)
                return self.truncate(m), o.truncate(m)
            return self, o
        return self, Jet.const(o, self.m, self.n)

    def __add__(self, o):
        a, b = self._coerce(o)
        return Jet(a.c + b.c, a.m)

    __radd__ = __add__

    def __sub__(self, o):
        a, b = self._coerce(o)
        return Jet(a.c - b.c, a.m)

    def __rsub__(self, o):
        a, b = self._coerce(o)
        return Jet(b.c - a.c, a.m)

    def __neg__(self):
        return Jet(-self.c, self.m)

    def __mul__(self, o):
        if not isinstance(o, Jet):
            return Jet(self.c * o, self.m)
        a, b = self._coerce(o)
        m = a.m
        out = Jet.zeros(m, a.n)
        for i1 in range(m + 1):
            for j1 in range(m + 1 - i1):
                ca = a.c[i1, j1]
                for i2 in range(m + 1 - i1 - j1):
                    for j2 in range(m + 1 - i1 - j1 - i2):
                        out.c[i1 + i2, j1 + j2] += ca * b.c[i2, j2]
        return out

    __rmul__ = __mul__

    def __truediv__(self, o):
        if not isinstance(o, Jet):
            return Jet(self.c / o, self.m)
        return self * o.recip()

    def __rtruediv__(self, o):
        return self.recip() * o

    def __pow__(self, k: int):
        assert isinstance(k, int) and k >= 0
        out = Jet.const(1.0, self.m, self.n)
        for _ in range(k):
            out = out * self
        return out

    # ---------------------------------------------------------------- univariate functions
    def apply(self, derivs) -> "Jet":
        """g(self) given derivs = [g(v0), g'(v0), ..., g^(m)(v0)] (arrays)."""
        v0 = self.c[0, 0]
        h = Jet(self.c.copy(), self.m)
        h.c[0, 0] = 0.0
        out = Jet.const(derivs[0], self.m, self.n)
        hk = Jet.const(1.0, self.m, self.n)
        for k in range(1, self.m + 1):
            hk = hk * h
            out = out + hk * (derivs[k] / math.factorial(k))
        del v0
        return out

    def recip(self) -> "Jet":
        v = self.c[0, 0]
        return self.apply([(-1.0) ** k * math.factorial(k) / v ** (k + 1) for k in range(self.m + 1)])

    def exp(self) -> "Jet":
        e = np.exp(self.c[0, 0])
        return self.apply([e] * (self.m + 1))

    def log(self) -> "Jet":
        v = self.c[0, 0]
        ds = [np.log(v)] + [(-1.0) ** (k - 1) * math.factorial(k - 1) / v ** k for k in range(1, self.m + 1)]
        return self.apply(ds)

    # ---------------------------------------------------------------- composition
    def compose(self, X: "Jet", Y: "Jet") -> "Jet":
        """F(X(a,b), Y(a,b)) where self = F is a jet at (X.val, Y.val)."""
        m = min(self.m, X.m, Y.m)
        dX = X.truncate(m)
        dX.c[0, 0] = 0.0
        dY = Y.truncate(m)
        dY.c[0, 0] = 0.0
        out = Jet.zeros(m, self.n)
        px = [Jet.const(1.0, m, self.n)]
        py = [Jet.const(1.0, m, self.n)]
        for _ in range(m):
            px.append(px[-1] * dX)
            py.append(py[-1] * dY)
        for i in range(m + 1):
            for j in range(m + 1 - i):
                out = out + (px[i] * py[j]) * self.c[i, j]
        return out


def invert_map(X: Jet, Y: Jet):
    """Given the map (a,b) -> (X(a,b), Y(a,b)) as jets at (a0,b0), return jets A(x,y), B(x,y)
    of the inverse map at (X0, Y0), such that A.val = a0 is NOT known here: the caller passes
    a0, b0 by adding them afterwards. Returns (dA, dB) with zero constant terms."""
    m = X.m
    n = X.n
    # Linear part L = [[X_a, X_b], [Y_a, Y_b]]
    xa, xb, ya, yb = X.c[1, 0], X.c[0, 1], Y.c[1, 0], Y.c[0, 1]
    det = xa * yb - xb * ya
    ia, ib, ic, id_ = yb / det, -xb / det, -ya / det, xa / det
    # identity jets in (x, y) with zero constant term
    ex = Jet.zeros(m, n)
    ey = Jet.zeros(m, n)
    ex.c[1, 0] = 1.0
    ey.c[0, 1] = 1.0
    dXs = X.truncate(m)
    dXs.c[0, 0] = 0.0
    dYs = Y.truncate(m)
    dYs.c[0, 0] = 0.0
    A = ex * ia + ey * ib
    B = ex * ic + ey * id_
    for _ in range(m):
        rX = dXs.compose(A, B) - ex
        rY = dYs.compose(A, B) - ey
        A = A - (rX * ia + rY * ib)
        B = B - (rX * ic + rY * id_)
    return A, B

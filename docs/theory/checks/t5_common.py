"""Shared helpers for the T5 (radial conduction) verification scripts.

Conventions (see docs/theory/T5-radial-conduction.md):
  * every element carries Chebyshev trial/test functions T_j(xi), xi in [-1,1];
  * generic element equation  C(x) u_t = (a(x) u_x)_x + f(x),  flux Phi = a u_x,
      r-form (off-axis layers):  x=r,    C=r*rho*c,  a=r*k,   f=r*q
      s-form (axis element)   :  x=s=r², C=rho*c/2, a=2*s*k, f=q/2
    in both cases Phi = r k dT/dr  (heat per radian, positive outward-gradient sign).
  * The Galerkin forms are evaluated with Gauss-Legendre quadrature of sufficient order,
    hence exactly for polynomial coefficients.
"""
import numpy as np
from numpy.polynomial import chebyshev as Cb
from numpy.polynomial import legendre as Lg

_fails = []


def check(name, ok, info=""):
    print(("PASS" if ok else "FAIL") + "  " + name + ("  [" + info + "]" if info else ""))
    if not ok:
        _fails.append(name)
    return ok


def finish():
    if _fails:
        print("\nFAILED: %d check(s): %s" % (len(_fails), ", ".join(_fails)))
        raise SystemExit(1)
    print("\nall checks passed")


def cheb_vals(N, xi):
    """V[q,j]=T_j(xi_q), D[q,j]=T_j'(xi_q)."""
    xi = np.atleast_1d(np.asarray(xi, float))
    V = Cb.chebvander(xi, N)
    D = np.zeros_like(V)
    for j in range(N + 1):
        c = np.zeros(N + 1)
        c[j] = 1
        D[:, j] = Cb.chebval(xi, Cb.chebder(c)) if j > 0 else 0.0
    return V, D


def cgl(N):
    return np.cos(np.pi * np.arange(N + 1) / N)


def elem_mats(N, xa, xb, Cf, af, nq=None):
    """Mass M_ab=int T_a T_b C dx, stiffness K_ab=int T_a' T_b' a dx (derivatives in x)."""
    nq = nq or (2 * N + 6)
    xg, wg = Lg.leggauss(nq)
    h = 0.5 * (xb - xa)
    x = 0.5 * (xa + xb) + h * xg
    V, D = cheb_vals(N, xg)
    Cx, ax = Cf(x), af(x)
    M = h * (V.T * (wg * Cx)) @ V
    K = (D.T * (wg * ax)) @ D / h
    return M, K


def trace(N, side):
    """T_j(+-1) (side=+1 right, -1 left) and d/dxi T_j (+-1)."""
    V, D = cheb_vals(N, [float(side)])
    return V[0], D[0]


def chebnorm_gram(N, xa, xb, wf, deg):
    """Gram matrix of T_0..T_deg in weight wf(x) on [xa,xb] (xi-measure dx)."""
    nq = 2 * deg + 6
    xg, wg = Lg.leggauss(nq)
    h = 0.5 * (xb - xa)
    x = 0.5 * (xa + xb) + h * xg
    V = Cb.chebvander(xg, deg)
    return h * (V.T * (wg * wf(x))) @ V


class Chain:
    """1D chain of elements with SIP / resistive faces.  Assembles global M, K (symmetric SIPG)."""

    def __init__(self, elems, faces, sigma_fac=1.0):
        # elems: list of dict(N,xa,xb,C,a)   faces: list of dict(kind='sip'|'gap', H=conductance (flux units))
        self.elems, self.faces, self.sf = elems, faces, sigma_fac
        self.off = np.cumsum([0] + [e["N"] + 1 for e in elems])
        self.n = self.off[-1]

    def mu(self, e, side):
        """Exact weighted trace constant mu = a_f^2 * K_{N-1}(face), K = Christoffel function of
        P_{N-1} in weight a (derivative-trace inequality for flux a u_x)."""
        N, xa, xb = e["N"], e["xa"], e["xb"]
        xf = xb if side > 0 else xa
        af = float(e["a"](np.array([xf]))[0])
        if N == 0:
            return 0.0
        G = chebnorm_gram(N, xa, xb, e["a"], N - 1)
        v = Cb.chebvander(np.array([float(side)]), N - 1)[0]
        Kf = v @ np.linalg.solve(G, v)
        # derivative trace relation: u_x in P_{N-1}; weight a in x-measure
        return af ** 2 * Kf

    def assemble(self):
        n = self.n
        M = np.zeros((n, n))
        K = np.zeros((n, n))
        for i, e in enumerate(self.elems):
            s = slice(self.off[i], self.off[i + 1])
            Me, Ke = elem_mats(e["N"], e["xa"], e["xb"], e["C"], e["a"])
            M[s, s] += Me
            K[s, s] += Ke
        for i, f in enumerate(self.faces):
            eL, eR = self.elems[i], self.elems[i + 1]
            sL = slice(self.off[i], self.off[i + 1])
            sR = slice(self.off[i + 1], self.off[i + 2])
            vL, dL = trace(eL["N"], +1)
            vR, dR = trace(eR["N"], -1)
            hL, hR = 0.5 * (eL["xb"] - eL["xa"]), 0.5 * (eR["xb"] - eR["xa"])
            aL = float(eL["a"](np.array([eL["xb"]]))[0])
            aR = float(eR["a"](np.array([eR["xa"]]))[0])
            # jump [u] = u_L - u_R as linear functional on global dofs
            J = np.zeros(n)
            J[sL] = vL
            J[sR] = -vR
            if f["kind"] == "gap":
                K += (f["H"](0.0, 0.0) if callable(f["H"]) else f["H"]) * np.outer(J, J)
            else:
                Fl = np.zeros(n)  # flux functional {a u_x}
                Fl[sL] += 0.5 * aL * dL / hL
                Fl[sR] += 0.5 * aR * dR / hR
                sig = self.sf * (self.mu(eL, +1) + self.mu(eR, -1))
                K += -np.outer(Fl, J) - np.outer(J, Fl) + sig * np.outer(J, J)
        return M, K

    def surface_vec(self, which="outer"):
        v, _ = trace(self.elems[-1]["N"], +1)
        g = np.zeros(self.n)
        g[self.off[-2]:self.off[-1]] = v
        return g

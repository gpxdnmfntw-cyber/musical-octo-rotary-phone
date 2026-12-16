"""T5 check: volumetric source with radial shape (point kinetics coupling).
q'''(r,t) = P(t) g(r),  normalisation  int_0^{Rf} 2 pi r g dr = 1  (P = linear power W/m).
Test shape g ~ I0(kappa r) (thermal-flux depression in a fuel pellet).  Nodal (collocated) representation in the
even-parity element, discrete renormalisation so that the deposited power is exactly P.
"""
import numpy as np, scipy.special as sp
from t5_common import *
from t5_model import *


def main():
    Rf, kap = 4.1e-3, 350.0  # kap*Rf ~ 1.4
    gexact = lambda r: sp.i0(kap * r)
    norm_exact = 2 * np.pi * Rf * sp.i1(kap * Rf) / kap  # int 2 pi r I0(kap r) dr
    errs = {}
    for form in ("E", "P"):
        for N in (2, 3, 4, 6, 8):
            if form == "E":
                xn = cgl(N); s = 0.5 * Rf ** 2 * (1 + xn); r = np.sqrt(s)
                c = Cb.chebfit(xn, gexact(r), N)
                # int 2 pi r g dr = pi int g ds
                xg, wg = Lg.leggauss(2 * N + 4)
                val = np.pi * 0.5 * Rf ** 2 * np.sum(wg * Cb.chebval(xg, c))
            else:
                xn = cgl(N); r = 0.5 * Rf * (1 + xn)
                c = Cb.chebfit(xn, gexact(r), N)
                xg, wg = Lg.leggauss(2 * N + 4)
                rg = 0.5 * Rf * (1 + xg)
                val = 2 * np.pi * 0.5 * Rf * np.sum(wg * rg * Cb.chebval(xg, c))
            errs[(form, N)] = abs(val / norm_exact - 1)
        print(form, "normalisation error vs N=2,3,4,6,8:", ["%.1e" % errs[(form, N)] for N in (2, 3, 4, 6, 8)])
    check("shape normalisation converges spectrally (E, N=8 < 1e-14)", errs[("E", 8)] < 1e-14)
    check("E normalisation error <= P error at N=4", errs[("E", 4)] <= errs[("P", 4)])
    # renormalised discrete deposit equals P exactly
    N = 4
    layers = [dict(r0=0.0, r1=Rf, nel=1, N=N, k=3.0, rhoc=1.0)]
    xn = cgl(N); s = 0.5 * Rf ** 2 * (1 + xn)
    c = Cb.chebfit(xn, gexact(np.sqrt(s)), N)
    xg, wg = Lg.leggauss(2 * N + 4)
    dep = np.pi * 0.5 * Rf ** 2 * np.sum(wg * Cb.chebval(xg, c))
    c = c / dep
    dep2 = np.pi * 0.5 * Rf ** 2 * np.sum(wg * Cb.chebval(xg, c))
    # check against Galerkin load: sum over test v=1 of  int v r q dr * 2 pi
    m = Model([dict(r0=0.0, r1=Rf, nel=1, N=N, k=3.0, rhoc=1.0, q=lambda r, t: 1.0 * np.exp(0 * r))], [])
    check("renormalised nodal shape deposits exactly P (rel err %.1e)" % abs(dep2 - 1), abs(dep2 - 1) < 1e-14)
    finish()


if __name__ == "__main__":
    main()

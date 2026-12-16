"""T5 check: coercivity with temperature-dependent k -- the weight is the INTERPOLANT k_h, not the nodal values.
Prop. 5.1 needs a_h = geo * k_h > 0 on the element; nodal positivity does not imply it (steep fronts, low N).
Safeguard (t5_model.damp_k): if min k_h < kappa*k_nodal_min (kappa=1/2), the higher Chebyshev coefficients are
scaled by the largest s in [0,1] such that the exact minimum of k_s on [-1,1] (cheb_minmax) is still >= kappa*k_nodal_min,
found by bisection (min_x k_s is concave in s, so the admissible set is an interval). kc_0 is never changed.
The earlier coefficient bound kc_0 - s*sum|kc_j| is NOT used (it was never positive in the probes).
Probe: nodal k = 1+(ratio-1)/2 (1+tanh((xi-0.1)/w)) at CGL nodes (the steep-front probe of the review)."""
import numpy as np, scipy.linalg as sl
from t5_common import *
from t5_model import *


def kh_min_max(kc):
    xi = np.linspace(-1, 1, 4001)
    v = Cb.chebval(xi, kc)
    return v.min(), v.max()


def main():
    cases = [(6, 0.15, 10), (8, 0.05, 10), (6, 0.05, 30), (4, 0.05, 10), (10, 0.02, 100)]
    for (N, w, ratio) in cases:
        xn = cgl(N)
        kn = 1 + (ratio - 1) * 0.5 * (1 + np.tanh((xn - 0.1) / w))
        kc = np.linalg.solve(Cb.chebvander(xn, N), kn)
        mn, mx = kh_min_max(kc)
        # axis s-element stiffness with a = 2 s k_h(s) on s in [0,1], and a two-element SIP chain
        def stiff(kcc):
            a = lambda x: 2 * x * Cb.chebval(2 * x - 1, kcc)
            M, K = elem_mats(N, 0.0, 1.0, lambda x: 0.5 + 0 * x, a)
            return sl.eigvalsh(0.5 * (K + K.T), M)
        e_raw = stiff(kc).min()
        ks, s, klo, khi = damp_k(kc, kn.min())
        mn2, mx2 = kh_min_max(ks)
        e_s = stiff(ks).min()
        cert_raw = kc[0] - np.abs(kc[1:]).sum()
        print("N=%d w=%.2f ratio=%g: raw min k_h=%.3f (coefficient bound %.3f), K_e min eig %.2e | damped s=%.3f min k_h=%.3f (bound %.3f) max=%.3f<=k_hi=%.3f, K_e min eig %.1e"
              % (N, w, ratio, mn, cert_raw, e_raw, s, mn2, klo, mx2, khi, e_s))
        check("N=%d w=%.2f r=%g: damped interpolant has min k_h >= 0.5 k_nodal_min and k_lo,k_hi exact (grid agrees to 1e-4)" % (N, w, ratio),
              klo >= 0.5 * kn.min() - 1e-9 and abs(mn2 - klo) < 1e-4 and abs(mx2 - khi) < 1e-4)
        check("   damped element stiffness PSD (min eig %.1e relative to max)" % (e_s), e_s > -1e-10 * max(1, stiff(ks).max()))
        if ratio >= 30:
            check("   raw interpolant is NOT positive here (min %.2f) and the raw stiffness is indefinite (%.1e)" % (mn, e_raw), e_raw < -1e-8)
        if mn < 0.5 * kn.min():
            check("   safeguard active (s<1), s=%.2f" % s, s < 1)
        else:
            check("   safeguard inactive (raw min k_h %.2f >= 0.5 k_min): s=1" % mn, s == 1.0)
    # smooth profile: safeguard must not change the discretisation
    N = 8
    xn = cgl(N)
    kn = 1 + 4 * 0.5 * (1 + np.tanh((xn - 0.1) / 0.5))
    kc = np.linalg.solve(Cb.chebvander(xn, N), kn)
    ks, s, klo, khi = damp_k(kc, kn.min())
    check("smooth resolved profile: s=1 (interpolant unchanged)", s == 1.0 and np.allclose(ks, kc))
    # SIP chain with damped weights: exact mu from the Gram solve is valid and sigma=mu_L+mu_R gives PSD K
    N, w, ratio = 6, 0.05, 30
    xn = cgl(N)
    kn = 1 + (ratio - 1) * 0.5 * (1 + np.tanh((xn - 0.1) / w))
    kc = np.linalg.solve(Cb.chebvander(xn, N), kn)
    ks, s, klo, khi = damp_k(kc, kn.min())
    e1 = dict(N=N, xa=0.0, xb=1.0, C=lambda x: 0.5 + 0 * x, a=lambda x: 2 * x * Cb.chebval(2 * x - 1, ks), form="s")
    e2 = dict(N=N, xa=1.0, xb=2.0, C=lambda x: x, a=lambda x: x * 3.0, form="r")
    for sf, expect in ((1.0, True), (0.5, True)):
        ch = Chain([e1, e2], [dict(kind="sip", H=None)], sigma_fac=sf)
        M, K = ch.assemble()
        w_ = sl.eigh(0.5 * (K + K.T), M, eigvals_only=True)
        check("SIP chain with damped k_h, sigma_fac=%.1f (delta=%s): PSD (min eig %.1e)" % (sf, "1/2" if sf == 1 else "1", w_.min()), w_.min() > -1e-9 * w_.max())
    finish()


if __name__ == "__main__":
    main()

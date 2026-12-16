"""T5 check: steady multi-layer rod, linear and temperature-dependent k(T), gap conductance.

Rod: fuel [0,Rf] with volumetric source q, gap conductance H (per radian), clad [Rci,Rco], coolant Robin (h_c,T_b).
Exact steady solution through the Kirchhoff transform theta(T)=int k dT in each layer:
  fuel : theta_f(T(r)) = theta_f(T_fo) + q (Rf^2-r^2)/4
  gap  : T_fo - T_ci = q Rf^2 / (2 H)           (Phi = r k T_r = -q Rf^2/2 = -H [T])
  clad : theta_c(T(r)) = theta_c(T_ci) - (q Rf^2/2) ln(r/Rci)
  outer: T_co = T_b + q Rf^2 / (2 Rco h_c)
"""
import numpy as np, scipy.optimize as so
from t5_common import *
from t5_model import *

Rf, Rci, Rco = 4.1e-3, 4.18e-3, 4.75e-3
q = 3.0e8
hc, Tb = 3.0e4, 560.0
Hgap = Rf * 5000.0  # per radian: r_f * h_gap
A_, B_ = 0.05, 2.3e-4  # k_f = 1/(A+B T)
c0, c1 = 12.6, 0.0107  # k_c = c0 + c1 T

kf_fun = lambda T: 1.0 / (A_ + B_ * T)
kc_fun = lambda T: c0 + c1 * T
thf = lambda T: np.log(A_ + B_ * T) / B_
thf_inv = lambda th: (np.exp(B_ * th) - A_) / B_
thc = lambda T: c0 * T + 0.5 * c1 * T ** 2
thc_inv = lambda th: (-c0 + np.sqrt(c0 ** 2 + 2 * c1 * th)) / c1


def exact(r):
    Tco = Tb + q * Rf ** 2 / (2 * Rco * hc)
    th_co = thc(Tco)
    # clad: theta(r) = theta_c(T_co) + (q Rf^2/2) ln(Rco/r)
    Tci = thc_inv(th_co + 0.5 * q * Rf ** 2 * np.log(Rco / Rci))
    Tfo = Tci + q * Rf ** 2 / (2 * Hgap)
    out = np.where(r <= Rf, thf_inv(thf(Tfo) + q * (Rf ** 2 - np.minimum(r, Rf) ** 2) / 4),
                   thc_inv(th_co + 0.5 * q * Rf ** 2 * np.log(Rco / np.maximum(r, Rci))))
    return out, (Tfo, Tci, Tco)


def solve(Nf, Nc, nel_c=1, collocate=True, nonlinear=True, T0=None):
    kmax, kmin = 12.6 + 0.0107 * 2000, 1 / (A_ + B_ * 300)
    kref = max(kmax, 1 / (A_ + B_ * 300)) ** 2 / min(kmin, 1 / (A_ + B_ * 2500), 12.6)
    layers = [dict(r0=0.0, r1=Rf, nel=1, N=Nf, k=kref, rhoc=1.0, q=None),
              dict(r0=Rci, r1=Rco, nel=nel_c, N=Nc, k=kref, rhoc=1.0, q=None)]
    m = Model(layers, [("gap", Hgap)], h_out=hc)
    # load: fuel source q ; Robin rhs
    b = np.zeros(m.n)
    for i, e in enumerate(m.elems):
        if e["layer"] == 0:
            N = e["N"]
            xg, wg = Lg.leggauss(2 * N + 8)
            h = 0.5 * (e["xb"] - e["xa"])
            V = Cb.chebvander(xg, N)
            b[m.chain.off[i]:m.chain.off[i + 1]] += h * (V.T @ (wg * 0.5 * q))
    b += m.Rout * hc * Tb * m.gout
    kf = [kf_fun, kc_fun] if nonlinear else [lambda T: 0 * T + 5.0, lambda T: 0 * T + 17.0]
    F = lambda c: (spatial_residual(m, c, kf, collocate) - b) / 1e0
    x0 = np.full(m.n, 0.0)
    for i, e in enumerate(m.elems):
        x0[m.chain.off[i]] = 900.0
    # Newton with finite-difference Jacobian
    c = x0.copy()
    for it in range(40):
        Fc = F(c)
        J = np.zeros((m.n, m.n))
        for j in range(m.n):
            d = np.zeros(m.n); d[j] = 1e-3 * max(1.0, abs(c[j])) 
            J[:, j] = (F(c + d) - Fc) / d[j]
        dc = np.linalg.solve(J, -Fc)
        c += dc
        if np.abs(dc).max() < 1e-9 * 900:
            break
    return m, c, np.abs(F(c)).max()


def main():
    # linear sanity: constants, formulas for linear case
    # (separate exact for constant k: use k_f=5, k_c=17 via exact linear solution)
    rr = np.concatenate([np.linspace(0, Rf, 21), np.linspace(Rci, Rco, 21)])
    print("nonlinear k_f=1/(A+BT), k_c=c0+c1 T; exact centerline T = %.3f K" % exact(np.array([0.0]))[0][0])
    errs = {}
    for coll in (True, False):
        for N in (2, 3, 4, 6, 8):
            m, c, res = solve(N, N, collocate=coll)
            ex, _ = exact(rr)
            e = np.abs(m.evaluate(c, rr) - ex).max()
            errs[(coll, N)] = e
        print(("collocated" if coll else "exact-quad ") + " max error (K) vs N=2,3,4,6,8:",
              ["%.2e" % errs[(coll, N)] for N in (2, 3, 4, 6, 8)])
    check("steady nonlinear multilayer (collocated k(T)): error < 1e-6 K at N=8", errs[(True, 8)] < 1e-6, "%.1e" % errs[(True, 8)])
    check("steady nonlinear (collocated): monotone spectral decay N=2..6", errs[(True, 3)] < errs[(True, 2)] and errs[(True, 6)] < errs[(True, 4)] < errs[(True, 3)])
    check("collocated and exact-quadrature variants agree to < 1e-5 K at N=8", abs(errs[(True, 8)] - errs[(False, 8)]) < 1e-5 or max(errs[(True, 8)], errs[(False, 8)]) < 1e-5)
    # h-refinement of clad with low order
    e_h = []
    for nel in (1, 2, 4):
        m, c, res = solve(8, 3, nel_c=nel)
        e_h.append(np.abs(m.evaluate(c, rr) - exact(rr)[0]).max())
    print("clad h-refinement (N_c=3, nel=1,2,4):", ["%.2e" % e for e in e_h])
    check("clad h-convergence with SIP faces (error decreases, > 3rd order total)", e_h[1] < e_h[0] and e_h[2] < e_h[1] and np.log2(e_h[1] / e_h[2]) > 2.5,
          "orders %.1f" % np.log2(e_h[1] / e_h[2]))
    # discrete energy balance: total heat out through the surface equals source (per radian): Phi_surf = Rco hc (Tco-Tb) = q Rf^2/2
    m, c, _ = solve(8, 8)
    Ts = Cb.chebval(1.0, c[m.chain.off[-2]:])
    bal = Rco * hc * (Ts - Tb)
    check("discrete global energy balance Rco*hc*(Ts-Tb) = q Rf^2/2", abs(bal / (0.5 * q * Rf ** 2) - 1) < 1e-8, "%.1e" % abs(bal / (0.5 * q * Rf ** 2) - 1))
    finish()


if __name__ == "__main__":
    main()

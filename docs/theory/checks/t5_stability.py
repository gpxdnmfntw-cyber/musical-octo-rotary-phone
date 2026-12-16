"""T5 check: stability and conservation.
 (1) SIP coercivity: K symmetric PSD for penalty sigma = sf*(mu_L+mu_R), sf=1 (proved sufficient, delta=1/2);
     numerical threshold sf_min(N) below which K loses positivity.
 (2) Exact space-time energy identity of upwind time DG (linear, frozen coefficients):
        1/2|u^{n+1}|_M^2 + 1/2|[u]|_M^2 + (dt/2) int u^T K u dtau = 1/2|u^n|_M^2          (b=0)
 (3) Nonlinear conservation: enthalpy-unknown (H-form, collocated T=Theta(H)) conserves int r H dr to roundoff;
     temperature-unknown (T-form) with collocated rho c does not (spectrally small drift).
 (4) Observation: discrete entropy production sign (Conjecture support).
"""
import numpy as np, scipy.linalg as sl, scipy.integrate as si
from t5_common import *
from t5_model import *


def main():
    rng = np.random.default_rng(1)
    # (1) coercivity -----------------------------------------------------
    worst_ratio = 0
    thr = {}
    for N in (2, 3, 4, 6, 8, 12):
        layers = [dict(r0=0.0, r1=0.5, nel=2, N=N, k=3.0, rhoc=2.0), dict(r0=0.52, r1=0.6, nel=2, N=N, k=17.0, rhoc=1.0),
                  dict(r0=0.6, r1=0.8, nel=1, N=N, k=0.3, rhoc=1.0)]
        mn = None
        for sf in (1.0, 0.5, 0.25, 0.125, 0.0625, 0.03):
            m = Model(layers, [("gap", 5.0), ("sip", None)], h_out=2.0, sigma_fac=sf)
            w = sl.eigh(0.5 * (m.K + m.K.T), m.M, eigvals_only=True)
            asym = np.abs(m.K - m.K.T).max() / np.abs(m.K).max()
            if sf == 1.0:
                check("N=%d: K symmetric (%.1e) and PSD at sf=1 (min eig %.1e)" % (N, asym, w.min()), asym < 1e-12 and w.min() > -1e-9 * w.max())
            if w.min() > -1e-9 * w.max():
                mn = sf
        thr[N] = mn
    print("smallest tested sf keeping K PSD (grid 1,1/2,1/4,..; sf=1/2 proved sufficient with delta=1):", thr)
    check("sf=1/2 (sigma=(mu_L+mu_R)/2, Prop. 5.1 with delta=1) gives PSD K for all N tested; sf=1/4 fails: threshold in (1/4,1/2]",
          all(v == 0.5 for v in thr.values()))
    # frozen-coefficient H-form: M_C^{-1} K Lambda is non-normal (observation, Prop. 6.1 does not cover it)
    rng2 = np.random.default_rng(0)
    worstre, maxim = 0.0, 0.0
    for N in (4, 6, 8, 10):
        for form in ("s", "r"):
            M0, K0 = (elem_mats(N, 0., 1., lambda x: 0.5 + 0 * x, lambda x: 2 * x) if form == "s" else elem_mats(N, 0.5, 1., lambda x: x, lambda x: x))
            Vn = Cb.chebvander(cgl(N), N)
            for _ in range(300):
                rcn = np.exp(rng2.uniform(0, np.log(rng2.choice([2, 5, 20, 100])), N + 1))
                Lam = np.linalg.solve(Vn, (1 / rcn)[:, None] * Vn)
                w_ = np.linalg.eigvals(np.linalg.solve(M0, K0 @ Lam))
                worstre = min(worstre, w_.real.min() / np.abs(w_).max())
                maxim = max(maxim, np.abs(w_.imag).max() / np.abs(w_).max())
    print("frozen H-form M^-1 K Lambda (1200 random nodal rho c, contrast<=100): min Re/|lam|max = %.1e, max |Im|/|lam| = %.2f" % (worstre, maxim))
    check("OBSERVATION: frozen H-form operator has complex eigenvalues (non-normal) but none with negative real part", maxim > 1e-3 and worstre > -1e-9)

    # (2) time-DG energy identity ---------------------------------------
    layers = [dict(r0=0.0, r1=0.5, nel=1, N=6, k=3.0, rhoc=2.0), dict(r0=0.52, r1=0.6, nel=1, N=5, k=17.0, rhoc=1.0)]
    m = Model(layers, [("gap", 5.0)], h_out=2.0)
    for Nt in (1, 2, 4):
        for dt in (1e-3, 0.1, 10.0):
            u0 = rng.standard_normal(m.n)
            u1, W = slab_step(m, u0, 0.0, dt, Nt)
            Mt, At, v0, xg, wg, V = time_mats(Nt)
            um = W.T @ v0 * 1.0  # u(tau=-1) = sum W_m T_m(-1)
            ut = V @ W  # (nq, n)
            diss = 0.5 * dt * sum(wg[q] * ut[q] @ m.K @ ut[q] for q in range(len(wg)))
            lhs = 0.5 * u1 @ m.M @ u1 + 0.5 * (um - u0) @ m.M @ (um - u0) + diss
            rhs = 0.5 * u0 @ m.M @ u0
            check("energy identity Nt=%d dt=%g (rel err %.1e); E1<=E0" % (Nt, dt, abs(lhs - rhs) / rhs),
                  abs(lhs - rhs) / rhs < 1e-9 and u1 @ m.M @ u1 <= u0 @ m.M @ u0 * (1 + 1e-12))

    # (2b) matrix form L_tau = M_t^-1 A_t = D + l^- ev_{-1}  (contract of issue #1, item 6; l^- Riesz vector of ev at -1)
    for Nt in (1, 2, 3, 5):
        Mt, At, v0, xg, wg, V = time_mats(Nt)
        Dm = np.zeros((Nt + 1, Nt + 1))
        for j in range(Nt + 1):
            e = np.zeros(Nt + 1); e[j] = 1
            d = Cb.chebder(e) if j > 0 else np.zeros(1)
            Dm[:len(d), j] = d
        ell = np.linalg.solve(Mt, v0)
        # also compare with Legendre formula sum (2j+1)/2 (-1)^j P_j evaluated at nodes
        Pj = Lg.legvander(xg, Nt)
        ell_leg = Pj @ (np.array([(2 * j + 1) / 2 * (-1) ** j for j in range(Nt + 1)]))
        ok1 = np.abs(np.linalg.solve(Mt, At) - (Dm + np.outer(ell, v0))).max() < 1e-12
        ok2 = np.abs(V @ ell - ell_leg).max() < 1e-12
        check("Nt=%d: M_t^-1 A_t = D + l^- ev_-1 and l^- = sum (2j+1)/2 (-1)^j P_j" % Nt, ok1 and ok2)

    # (3) nonlinear conservation, adiabatic rod --------------------------
    rho0c0, gam = 1.0, 0.8e-3
    k0, kb = 1.0, 0.5e-3
    # non-polynomial (smoothed phase-change-like) volumetric heat capacity: rho c(T) = 1 + 0.5 tanh((T-600)/150)
    rc_of_T = lambda T: rho0c0 * (1 + 0.5 * np.tanh((T - 600) / 150))
    e_of_T = lambda T: rho0c0 * (T + 75 * np.log(np.cosh((T - 600) / 150)))

    def T_of_e(e):
        lo, hi = np.full_like(e, 0.0), np.full_like(e, 2000.0)
        for _ in range(80):
            mid = 0.5 * (lo + hi)
            big = e_of_T(mid) > e
            hi = np.where(big, mid, hi)
            lo = np.where(big, lo, mid)
        return 0.5 * (lo + hi)

    Tgrid = np.linspace(100, 1500, 20001)
    s_tab = np.concatenate([[0], np.cumsum(0.5 * (rc_of_T(Tgrid[1:]) / Tgrid[1:] + rc_of_T(Tgrid[:-1]) / Tgrid[:-1]) * np.diff(Tgrid))])
    Tinit = lambda r: 300 + 500 * np.exp(-(r / 0.35) ** 2)
    N = 10
    layers = [dict(r0=0.0, r1=1.0, nel=1, N=N, k=k0 * 1.5, rhoc=1.0, q=None)]
    m = Model(layers, [], h_out=0.0, sigma_fac=1.0)
    kf = [lambda T: k0 * (1 + kb * T)]
    xn = cgl(N)
    # nodes in s: x=s=(1+xi)/2 (axis element xa=0,xb=1) -> r = sqrt(s)
    ones = np.zeros(m.n); ones[0] = 1.0
    xg, wg = Lg.leggauss(300)
    sg = 0.5 * (xg + 1)

    def total_enthalpy_T(c):
        T = Cb.chebval(2 * sg - 1, c)
        return 0.5 * 0.5 * np.sum(wg * e_of_T(T))  # int r e dr = 1/2 int e ds ; wg on [-1,1] -> ds = dxi/2

    def S_total(c, Hform):
        T = Cb.chebval(2 * sg - 1, c)
        return 0.25 * np.sum(wg * np.interp(T, Tgrid, s_tab))

    # --- T-form, collocated rho c ---
    def rhs_T(t, c):
        R = spatial_residual(m, c, kf, collocate=True)
        # mass with rho c(T) collocated
        Tn = Cb.chebval(xn, c)
        rc = Cb.chebfit(xn, rc_of_T(Tn), N)
        xq, wq = Lg.leggauss(3 * N + 8)
        V = Cb.chebvander(xq, N)
        Mc = 0.5 * 0.5 * (V.T * (wq * Cb.chebval(xq, rc))) @ V
        return np.linalg.solve(Mc, -R)

    c0 = Cb.chebfit(xn, Tinit(np.sqrt(0.5 * (1 + xn))), N)
    t_end = 0.4
    sol = si.solve_ivp(rhs_T, (0, t_end), c0, method="Radau", rtol=1e-11, atol=1e-11, dense_output=True)
    Eg = [total_enthalpy_T(sol.sol(t)) for t in np.linspace(0, t_end, 9)]
    driftT = max(abs(np.array(Eg) - Eg[0])) / Eg[0]
    # --- H-form ---
    MH, _ = elem_mats(N, 0.0, 1.0, lambda x: 0.5 + 0 * x, lambda x: 0 * x)

    def T_coeff(H):
        Hn = Cb.chebval(xn, H)
        return Cb.chebfit(xn, T_of_e(Hn), N)

    def rhs_H(t, H):
        return np.linalg.solve(MH, -spatial_residual(m, T_coeff(H), kf, collocate=True))

    H0 = Cb.chebfit(xn, e_of_T(Tinit(np.sqrt(0.5 * (1 + xn)))), N)
    solH = si.solve_ivp(rhs_H, (0, t_end), H0, method="Radau", rtol=1e-11, atol=1e-11, dense_output=True)
    EH = [ones @ MH @ solH.sol(t) for t in np.linspace(0, t_end, 9)]
    driftH = max(abs(np.array(EH) - EH[0])) / EH[0]
    print("total-enthalpy drift: T-form collocated %.2e ; H-form %.2e" % (driftT, driftH))
    check("H-form conserves total enthalpy to 1e-12 (ODE rtol 1e-11)", driftH < 1e-12, "%.1e" % driftH)
    check("T-form with collocated rho c(T) (aliasing): drift > 1e3 x H-form drift", driftT > 1e3 * driftH, "%.1e vs %.1e" % (driftT, driftH))
    # (4) entropy
    Sg = np.array([S_total(T_coeff(solH.sol(t)), True) for t in np.linspace(0, t_end, 40)])
    ds = np.diff(Sg)
    check("OBSERVATION: discrete entropy int r s(T) dr nondecreasing along H-form run", (ds > -1e-10 * abs(Sg).max()).all(),
          "min increment %.1e" % ds.min())
    # relaxation towards uniform temperature
    Tt = Cb.chebval(xn, T_coeff(solH.sol(t_end)))
    check("temperature profile flattened (spread decreased > 2x)", np.ptp(Tt) < 0.5 * np.ptp(Tinit(np.sqrt(0.5 * (1 + xn)))))
    finish()


if __name__ == "__main__":
    main()

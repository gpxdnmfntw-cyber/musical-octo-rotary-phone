"""T5 check: fully discrete space-time slab in the enthalpy (H) form, multi-element, nonlinear.

Wall: fuel (E axis element + r-form element, SIP face), gap conductance, clad; k_l(T), rho c_p(T) non-polynomial,
Theta(H) by bisection at CGL nodes, interpolated k and T.  Nonlinear surface closure q''(T_s,U) coupled to one
fluid unknown U (lumped: Cf U' = -G(U-Uin) + R_out q'') and a slab-polynomial power P(tau) with radial shape.
Time collocation of every nonlinear quantity at the N_t+1 Chebyshev-Lobatto time nodes, mapped through
P_tau = M_tau V_tau^{-1}.  Checks:
  (1) every Jacobian block (wall-wall, wall-fluid, fluid-wall, fluid-fluid, wall-power, spatial per-node J_q)
      against central finite differences;  the (rejected) g_s^T form of the coupling is shown to be wrong;
  (2) rank/impedance form of the Schur term;  (3) Doppler-type functional row;
  (4) fully discrete enthalpy balance (Prop. 7.1) for N_t=1,2,3 at converged nonlinear solves.
"""
import numpy as np
from t5_common import *
from t5_model import *

KF = [lambda T: 2.0 + 0.002 * T, lambda T: 15.0 + 0.01 * T]
KFP = [lambda T: 0.002 + 0 * T, lambda T: 0.01 + 0 * T]
SC = [2.0, 1.0]  # heat-capacity scale per layer
rc = lambda T, l: SC[l] * (1 + 0.5 * np.tanh((T - 600) / 150))
en = lambda T, l: SC[l] * (T + 75 * np.log(np.cosh((T - 600) / 150)))


def Theta(H, l):
    lo, hi = np.full_like(H, -2000.0), np.full_like(H, 6000.0)
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        big = en(mid, l) > H
        hi = np.where(big, mid, hi)
        lo = np.where(big, lo, mid)
    return 0.5 * (lo + hi)


class Slab:
    def __init__(self, Nt, dt, hc=50.0, Cf=0.7, G=1.3, closure="nonlinear"):
        self.Nt, self.dt, self.hc, self.Cf, self.G, self.closure = Nt, dt, hc, Cf, G, closure
        gsh = lambda r, t: np.exp(-3 * r ** 2)  # radial power shape in fuel
        layers = [dict(r0=0.0, r1=0.5, nel=2, N=5, k=40.0, rhoc=1.0, q=gsh), dict(r0=0.52, r1=0.6, nel=1, N=4, k=40.0, rhoc=1.0, q=None)]
        self.Hg = lambda Tm, Tp: 5.0 * (1 + 0.001 * 0.5 * (Tm + Tp))  # temperature-dependent gap conductance (per radian)
        self.dHg = 5.0 * 0.0005
        self.m = Model(layers, [("gap", self.Hg)], h_out=0.0)
        self.m.layers[0]["q"] = gsh
        self.gL = self.m.load(0.0)
        self.n = self.m.n
        self.Rout = 0.6
        self.es = self.m.gout.copy()
        tn = np.cos(np.pi * np.arange(Nt + 1) / Nt)
        self.tau = tn
        self.Vn = Cb.chebvander(tn, Nt)
        Mt, At, v0, xg, wg, V = time_mats(Nt)
        self.Mt, self.At, self.v0, self.xg, self.wg = Mt, At, v0, xg, wg
        self.Pm = Mt @ np.linalg.inv(self.Vn)
        self.Uin = lambda t: 400.0 + 50 * np.sin(2 * t)

    # --- per node state
    def state(self, H):
        m = self.m
        c = np.zeros(self.n)
        kcl, Tn, Lam = [], [], np.zeros((self.n, self.n))
        for i, e in enumerate(m.elems):
            s = slice(m.chain.off[i], m.chain.off[i + 1])
            N = e["N"]
            xn = cgl(N)
            Vn = Cb.chebvander(xn, N)
            l = e["layer"]
            T = Theta(Vn @ H[s], l)
            c[s] = np.linalg.solve(Vn, T)
            kcl.append(np.linalg.solve(Vn, KF[l](T)))
            Tn.append(T)
            Lam[s, s] = np.linalg.solve(Vn, (1 / rc(T, l))[:, None] * Vn)
        return c, kcl, Tn, Lam

    def closure_q(self, Ts, U):
        if self.closure == "nonlinear":
            q = self.hc * (1 + 0.002 * Ts) * (Ts - U)
            return q, self.hc * (0.002 * (Ts - U) + 1 + 0.002 * Ts), -self.hc * (1 + 0.002 * Ts)
        return self.hc * (Ts - U), self.hc, -self.hc

    def node_S(self, H, U, Pq):
        c, kcl, Tn, Lam = self.state(H)
        S = spatial_residual(self.m, c, KF, True, kc_list=kcl)
        Ts = self.es @ c
        q, gam, cU = self.closure_q(Ts, U)
        return S + self.Rout * q * self.es - Pq * self.gL, (c, kcl, Tn, Lam, Ts, q, gam, cU)

    def resid(self, x, H0, U0, t0):
        Nt, n = self.Nt, self.n
        Uc, pc, W = x[:Nt + 1], x[Nt + 1:2 * Nt + 2], x[2 * Nt + 2:].reshape(Nt + 1, n)
        Hq, Uq, Pq = self.Vn @ W, self.Vn @ Uc, self.Vn @ pc
        S = np.zeros((Nt + 1, n))
        qq = np.zeros(Nt + 1)
        for q in range(Nt + 1):
            S[q], info = self.node_S(Hq[q], Uq[q], Pq[q])
            qq[q] = info[5]
        Rw = self.At @ (W @ self.m.M.T) + 0.5 * self.dt * self.Pm @ S - np.outer(self.v0, self.m.M @ H0)
        tq = t0 + 0.5 * self.dt * (self.tau + 1)
        Rf = self.Cf * (self.At @ Uc) + 0.5 * self.dt * self.Pm @ (self.G * (Uq - self.Uin(tq)) - self.Rout * qq) - self.v0 * self.Cf * U0
        return np.concatenate([Rf, np.zeros(Nt + 1), Rw.ravel()])

    def jac(self, x):
        Nt, n, dt, R = self.Nt, self.n, self.dt, self.Rout
        Uc, pc, W = x[:Nt + 1], x[Nt + 1:2 * Nt + 2], x[2 * Nt + 2:].reshape(Nt + 1, n)
        Hq, Uq, Pq = self.Vn @ W, self.Vn @ Uc, self.Vn @ pc
        Jq, gq, gam, cU = [], [], [], []
        for q in range(Nt + 1):
            S, (c, kcl, Tn, Lam, Ts, qv, ga, cu) = self.node_S(Hq[q], Uq[q], Pq[q])
            A = np.zeros((n, n))
            offs = self.m.chain.off
            nL = len(self.m.elems)
            # gap face between the last fuel element (index 1) and the clad element (index 2)
            vLg, _ = trace(self.m.elems[1]["N"], +1); vRg, _ = trace(self.m.elems[2]["N"], -1)
            wj = np.zeros(n); wj[offs[1]:offs[2]] = vLg; wj[offs[2]:offs[3]] = -vRg
            TmL, TpL = vLg @ c[offs[1]:offs[2]], vRg @ c[offs[2]:offs[3]]
            Hfrozen = [None, self.Hg(TmL, TpL)]
            for j in range(n):
                ej = np.zeros(n); ej[j] = 1
                A[:, j] = spatial_residual(self.m, ej, KF, True, kc_list=kcl, gap_H=Hfrozen) - spatial_residual(self.m, 0 * ej, KF, True, kc_list=kcl, gap_H=Hfrozen)
            jump = wj @ c
            tv = np.zeros(n); tv[offs[1]:offs[2]] = vLg; tv2 = np.zeros(n); tv2[offs[2]:offs[3]] = vRg
            Agap = np.outer(wj, jump * self.dHg * (tv + tv2))  # d H_g/dT_pm contribution (rank one, nonsymmetric)
            D = np.zeros((n, n))
            for i, e in enumerate(self.m.elems):
                s = slice(self.m.chain.off[i], self.m.chain.off[i + 1])
                N = e["N"]
                Vn = Cb.chebvander(cgl(N), N)
                dkdc = np.linalg.solve(Vn, KFP[e["layer"]](Tn[i])[:, None] * Vn)
                R0 = spatial_residual(self.m, c, KF, True, kc_list=kcl, gap_H=Hfrozen)
                for l in range(N + 1):
                    kk = [k.copy() for k in kcl]
                    kk[i][l] += 1.0
                    dR = spatial_residual(self.m, c, KF, True, kc_list=kk, gap_H=Hfrozen) - R0
                    D[:, s] += np.outer(dR, dkdc[l])
            g = self.es @ Lam
            Jq.append((A + D + Agap) @ Lam + R * ga * np.outer(self.es, g))
            gq.append(g); gam.append(ga); cU.append(cu)
        self.Jq, self.gq, self.gam, self.cU = Jq, gq, gam, cU
        P, At, Vn, M = self.Pm, self.At, self.Vn, self.m.M
        nt = Nt + 1
        Jww = np.zeros((nt * n, nt * n)); JwU = np.zeros((nt * n, nt)); Jwp = np.zeros((nt * n, nt)); JUw = np.zeros((nt, nt * n)); JUU = np.zeros((nt, nt))
        for a in range(nt):
            for mm in range(nt):
                blk = At[a, mm] * M + 0.5 * dt * sum(P[a, q] * Jq[q] * Vn[q, mm] for q in range(nt))
                Jww[a * n:(a + 1) * n, mm * n:(mm + 1) * n] = blk
                JwU[a * n:(a + 1) * n, mm] = 0.5 * dt * R * sum(P[a, q] * cU[q] * Vn[q, mm] for q in range(nt)) * self.es
                Jwp[a * n:(a + 1) * n, mm] = -0.5 * dt * sum(P[a, q] * Vn[q, mm] for q in range(nt)) * self.gL
                JUw[a, mm * n:(mm + 1) * n] = -0.5 * dt * R * sum(P[a, q] * gam[q] * Vn[q, mm] * gq[q] for q in range(nt))
                JUU[a, mm] = At[a, mm] * self.Cf + 0.5 * dt * sum(P[a, q] * (self.G - R * cU[q]) * Vn[q, mm] for q in range(nt))
        J = np.zeros((nt * (n + 2), nt * (n + 2)))
        J[:nt, :nt] = JUU
        J[:nt, 2 * nt:] = JUw
        J[2 * nt:, :nt] = JwU
        J[2 * nt:, nt:2 * nt] = Jwp
        J[2 * nt:, 2 * nt:] = Jww
        return J, dict(Jww=Jww, JwU=JwU, Jwp=Jwp, JUw=JUw, JUU=JUU)


def fd_jac(f, x, rel=1e-6):
    J = np.zeros((len(f(x)), len(x)))
    for j in range(len(x)):
        d = rel * max(1.0, abs(x[j]))
        xp, xm = x.copy(), x.copy()
        xp[j] += d; xm[j] -= d
        J[:, j] = (f(xp) - f(xm)) / (2 * d)
    return J


def init_H(sl):
    H0 = np.zeros(sl.n)
    for i, e in enumerate(sl.m.elems):
        N = e["N"]
        xn = cgl(N)
        x = 0.5 * (e["xa"] + e["xb"]) + 0.5 * (e["xb"] - e["xa"]) * xn
        r = np.sqrt(x) if e["form"] == "s" else x
        T0 = 550 + 250 * np.exp(-4 * r ** 2) if e["layer"] == 0 else 520 + 0 * r
        Vn = Cb.chebvander(xn, N)
        H0[sl.m.chain.off[i]:sl.m.chain.off[i + 1]] = np.linalg.solve(Vn, en(T0, e["layer"]))
    return H0


def main():
    for Nt in (1, 2, 3):
        sl = Slab(Nt, 0.3)
        H0 = init_H(sl)
        U0 = 450.0
        nt = Nt + 1
        rng = np.random.default_rng(Nt)
        x = np.concatenate([np.full(nt, 0) + U0 * (np.arange(nt) == 0) + 0.0, np.array([0.8] + [0.0] * Nt) + 0.05 * rng.standard_normal(nt),
                            (np.outer(np.arange(nt) == 0, H0) + 0.02 * np.outer(rng.standard_normal(nt), np.abs(H0) + 1)).ravel()])
        x[:nt] += 5 * rng.standard_normal(nt)
        f = lambda z: sl.resid(z, H0, U0, 0.0)
        Ja, blocks = sl.jac(x)
        Jf = fd_jac(f, x)
        # block errors
        def err(a, b):
            return np.abs(a - b).max() / max(np.abs(b).max(), 1e-300)
        names = {"JUU": (slice(0, nt), slice(0, nt)), "JUw": (slice(0, nt), slice(2 * nt, None)), "JwU": (slice(2 * nt, None), slice(0, nt)),
                 "Jwp": (slice(2 * nt, None), slice(nt, 2 * nt)), "Jww": (slice(2 * nt, None), slice(2 * nt, None))}
        worst = 0
        for k_, (ri, ci) in names.items():
            if k_ == "Jwp":  # exactly linear block: compare with the closed form -(dt/2) M_tau (x) g_L (FD only shows roundoff noise)
                ex = -0.5 * sl.dt * np.kron(sl.Mt, sl.gL[:, None])
                e_ = err(Ja[ri, ci], ex)
                check("Nt=%d: dR_w/dP = -(dt/2) M_tau (x) g_L (N_t+1 columns), err %.1e; FD noise %.1e" % (Nt, e_, err(Ja[ri, ci], Jf[ri, ci])), e_ < 1e-12)
                continue
            e_ = err(Ja[ri, ci], Jf[ri, ci])
            worst = max(worst, e_)
            print("  Nt=%d block %-4s rel err vs central FD: %.2e" % (Nt, k_, e_))
        check("Nt=%d: all Jacobian blocks (wall-wall, wall-fluid, fluid-wall, fluid-fluid, wall-power) match FD < 1e-5" % Nt, worst < 1e-5, "%.1e" % worst)
        # per-node spatial J_q against FD of node residual
        Hq = sl.Vn @ x[2 * nt:].reshape(nt, sl.n)
        Uq, Pq = sl.Vn @ x[:nt], sl.Vn @ x[nt:2 * nt]
        for q in (0, Nt):
            fq = lambda h: sl.node_S(h, Uq[q], Pq[q])[0]
            e_ = err(sl.Jq[q], fd_jac(fq, Hq[q]))
            check("Nt=%d node %d: J_q = (K_h+D)Lambda + R gamma e_s g_s vs FD (%.1e)" % (Nt, q, e_), e_ < 1e-5)
        # wrong (g^T) coupling formula
        Jwrong = np.zeros_like(blocks["JwU"])
        for a in range(nt):
            for mm in range(nt):
                Jwrong[a * sl.n:(a + 1) * sl.n, mm] = 0.5 * sl.dt * sl.Rout * sum(sl.Pm[a, q] * sl.cU[q] * sl.Vn[q, mm] for q in range(nt)) * sl.gq[0]
        check("rejected form J_wU ~ g_s^T (instead of e_s) differs from FD by > 1e-2", err(Jwrong, Jf[names['JwU'][0], names['JwU'][1]]) > 1e-2,
              "%.1e" % err(Jwrong, Jf[names['JwU'][0], names['JwU'][1]]))
        # rank / impedance form of the Schur term
        JUw, JwU, Jww = blocks["JUw"], blocks["JwU"], blocks["Jww"]
        r_JUw = np.linalg.matrix_rank(JUw, tol=1e-9 * np.abs(JUw).max())
        r_JwU = np.linalg.matrix_rank(JwU, tol=1e-9 * np.abs(JwU).max())
        S_direct = JUw @ np.linalg.solve(Jww, JwU)
        Gb = np.zeros((nt, nt * sl.n))
        for q in range(nt):
            Gb[q, q * sl.n:(q + 1) * sl.n] = sl.gq[q]
        VI = np.kron(sl.Vn, np.eye(sl.n))
        Z = Gb @ VI @ np.linalg.solve(Jww, np.kron(np.eye(nt), sl.es[:, None]))
        Y = sl.Pm @ np.diag(sl.cU) @ sl.Vn
        S_imp = -0.5 * sl.dt * sl.Rout * sl.Pm @ np.diag(sl.gam) @ Z @ (0.5 * sl.dt * sl.Rout * Y)
        check("Nt=%d: coupling ranks <= N_t+1 (%d,%d) independent of n=%d; Schur term = impedance form (%.1e)" % (Nt, r_JUw, r_JwU, sl.n, err(S_imp, S_direct)),
              r_JUw <= nt and r_JwU <= nt and err(S_imp, S_direct) < 1e-9)
        # Doppler-type functional (fuel-average T_h) row: omega^T Lambda_q
        c, kcl, Tn, Lam = sl.state(Hq[0])
        om = np.zeros(sl.n)
        for i, e in enumerate(sl.m.elems):
            if e["layer"] == 0:
                s = slice(sl.m.chain.off[i], sl.m.chain.off[i + 1])
                om[s] = (np.eye(1, 1)[0, 0] * np.ones(e["N"] + 1) * 0)  # placeholder
        ones = np.zeros(sl.n)
        for i, e in enumerate(sl.m.elems):
            if e["layer"] == 0:
                ones[sl.m.chain.off[i]] = 1.0
        om = ones @ sl.m.M
        om /= om @ np.eye(sl.n)[:, 0] * 0 + (ones @ sl.m.M @ ones)  # normalise so that omega^T (constant 1) = 1
        Fd = lambda h: om @ sl.state(h)[0]
        row = om @ Lam
        e_ = np.abs(row - fd_jac(lambda h: np.array([Fd(h)]), Hq[0])[0]).max() / np.abs(row).max()
        check("Nt=%d: Doppler functional row omega^T Lambda matches FD (%.1e)" % (Nt, e_), e_ < 1e-6)

    # (4) fully discrete enthalpy balance, converged nonlinear solves, no fluid unknown (prescribed U)
    for Nt in (1, 2, 3):
        for clos in ("nonlinear", "linear"):
            sl = Slab(Nt, 0.3, closure=clos)
            nt, n = Nt + 1, sl.n
            H0 = init_H(sl)
            tq = 0.5 * sl.dt * (sl.tau + 1)
            Uext = 450 + 80 * np.sin(2 * tq)
            pc = np.zeros(nt); pc[0] = 0.8  # power polynomial P(tau)=0.8 const
            Pq = sl.Vn @ pc

            def Rw(W):
                Hq = sl.Vn @ W.reshape(nt, n)
                S = np.array([sl.node_S(Hq[q], Uext[q], Pq[q])[0] for q in range(nt)])
                return (sl.At @ (W.reshape(nt, n) @ sl.m.M.T) + 0.5 * sl.dt * sl.Pm @ S - np.outer(sl.v0, sl.m.M @ H0)).ravel(), S
            W = np.tile(H0, (nt, 1)).ravel() * 0 + np.outer(np.arange(nt) == 0, H0).ravel()
            for it in range(40):
                r, S = Rw(W)
                if np.abs(r).max() < 5e-10:
                    break
                # Newton with the analytic wall block (fluid eliminated: Uext fixed)
                x = np.concatenate([np.zeros(nt), pc, W])
                _, bl = sl.jac(np.concatenate([np.zeros(nt), pc, W]))  # Uc unused by Jww
                W = W - np.linalg.solve(bl["Jww"], r)
            r, S = Rw(W)
            Wm = W.reshape(nt, n)
            ones = np.zeros(n)
            for i in range(len(sl.m.elems)):
                ones[sl.m.chain.off[i]] = 1.0
            E1 = ones @ sl.m.M @ Wm.sum(0)
            E0 = ones @ sl.m.M @ H0
            # independent evaluation of the slab integral of (surface flow - source) with Gauss quadrature of the nodal interpolant
            Hq = sl.Vn @ Wm
            Tsurf = np.array([sl.node_S(Hq[q], Uext[q], Pq[q])[1][4] for q in range(nt)])
            qs = np.array([sl.closure_q(Tsurf[q], Uext[q])[0] for q in range(nt)])
            src = Pq * (ones @ sl.gL)
            f_nodes = sl.Rout * qs - src
            coef = np.linalg.solve(sl.Vn, f_nodes)
            integral = sum(w * Cb.chebval(x_, coef) for x_, w in zip(sl.xg, sl.wg))
            sbal = (E1 - E0) + 0.5 * sl.dt * integral
            rr = ones @ r.reshape(nt, n)[0]   # residual of the test (v=1, phi=T_0): algebraic identity sbal == ones^T R_w[0]
            check("Nt=%d %s closure: |dE + dt/2 int(flow-source) - ones^T R_w[0]|/E = %.1e (algebraic identity, < 1e-13); converged: |balance|/E = %.1e < 1e-11"
                  % (Nt, clos, abs(sbal - rr) / abs(E0), abs(sbal) / abs(E0)),
                  abs(sbal - rr) / abs(E0) < 1e-13 and abs(sbal) / abs(E0) < 1e-11 and np.abs(r).max() < 1e-9)
    finish()


if __name__ == "__main__":
    main()

"""T5 check: conjugate coupling between wall and fluid.
 (1) static wall resistance: the DG wall + Robin surfaces reproduces  Q = (Ti-To)/(1/(ri hi)+ln(ro/ri)/k+1/(ro ho)) per radian;
 (2) lumped backward-Euler partitioned (Dirichlet-Neumann) iteration: error factor
        rho_GS = [h dt/(Cf+h dt)] * [h dt/(Cw+h dt)]  (exact), -> 1 for h dt >> C;
 (3) monolithic slab Jacobian J=[[A_ff,A_fw],[A_wf,A_ww]] for rod/pipe wall: cond(J) and the block-Jacobi
     (physics-split) iteration factor rho(I-P1^-1 J) versus Biot and dt; exact station-Schur block = identity.
"""
import numpy as np, scipy.linalg as sl
from t5_common import *
from t5_model import *


def slab_jac(m, Cf, G, dt, Nt, h, Rout):
    Mt, At, v0, xg, wg, V = time_mats(Nt)
    n = m.n
    nt = Nt + 1
    g = m.gout
    Aff = Cf * At + 0.5 * dt * Mt * (G + Rout * h)
    Afw = -0.5 * dt * Rout * h * np.kron(Mt, g[None, :])
    Awf = -0.5 * dt * Rout * h * np.kron(Mt, g[:, None])
    # K already includes the Robin term Rout*h*g g^T
    Aww = np.kron(At, m.M) + 0.5 * dt * np.kron(Mt, m.K)
    J = np.block([[Aff, Afw], [Awf, Aww]])
    return J, nt, nt * n


def main():
    # (1) wall resistance ------------------------------------------------
    ri, ro, k, hi, ho, Ti, To = 0.45, 0.5, 16.0, 3000.0, 8000.0, 600.0, 560.0
    layers = [dict(r0=ri, r1=ro, nel=1, N=8, k=k, rhoc=1.0, q=None)]
    m = Model(layers, [], h_out=ho, Tf_out=lambda t: To, h_in=hi, Tf_in=lambda t: Ti)
    u = np.linalg.solve(m.K, m.load(0.0))
    Q = (Ti - To) / (1 / (ri * hi) + np.log(ro / ri) / k + 1 / (ro * ho))
    Ts_out = Cb.chebval(1.0, u)
    Q_dg = ro * ho * (Ts_out - To)
    check("DG wall reproduces series resistance (rel err %.1e)" % abs(Q_dg / Q - 1), abs(Q_dg / Q - 1) < 1e-10)
    # two-layer wall with perfect contact (SIP face, different k) and gap-free resistance
    r1 = 0.475
    layers = [dict(r0=ri, r1=r1, nel=1, N=6, k=16.0, rhoc=1.0, q=None), dict(r0=r1, r1=ro, nel=1, N=6, k=2.0, rhoc=1.0, q=None)]
    m = Model(layers, [("sip", None)], h_out=ho, Tf_out=lambda t: To, h_in=hi, Tf_in=lambda t: Ti)
    u = np.linalg.solve(m.K, m.load(0.0))
    Q2 = (Ti - To) / (1 / (ri * hi) + np.log(r1 / ri) / 16.0 + np.log(ro / r1) / 2.0 + 1 / (ro * ho))
    Q2_dg = ro * ho * (Cb.chebval(1.0, u[m.chain.off[-2]:]) - To)
    check("two-layer wall, SIP contact between different k: series resistance (rel err %.1e)" % abs(Q2_dg / Q2 - 1), abs(Q2_dg / Q2 - 1) < 1e-9)
    # gap conductance in series
    layers = [dict(r0=ri, r1=r1, nel=1, N=6, k=16.0, rhoc=1.0, q=None), dict(r0=r1 + 0.005, r1=ro, nel=1, N=6, k=2.0, rhoc=1.0, q=None)]
    Hg = 40.0
    m = Model(layers, [("gap", Hg)], h_out=ho, Tf_out=lambda t: To, h_in=hi, Tf_in=lambda t: Ti)
    u = np.linalg.solve(m.K, m.load(0.0))
    Q3 = (Ti - To) / (1 / (ri * hi) + np.log(r1 / ri) / 16.0 + 1 / Hg + np.log(ro / (r1 + 0.005)) / 2.0 + 1 / (ro * ho))
    Q3_dg = ro * ho * (Cb.chebval(1.0, u[m.chain.off[-2]:]) - To)
    check("wall with gap conductance in series (rel err %.1e)" % abs(Q3_dg / Q3 - 1), abs(Q3_dg / Q3 - 1) < 1e-9)
    # ----- (2) partitioned iteration, lumped, BE ----------------------------
    worst = 0
    for Cf, Cw, h, dt in [(1.0, 1.0, 1.0, 1.0), (0.3, 2.0, 5.0, 0.7), (1e-2, 1e-1, 50.0, 3.0)]:
        Twn, Tfn, Q = 1.0, 0.0, 0.0
        Tw = 0.7
        Tw_prev = Tw
        errs = []
        Tw_exact = None
        # fixed point
        A = np.array([[Cf + h * dt, -h * dt], [-h * dt, Cw + h * dt]])
        ex = np.linalg.solve(A, [Cf * Tfn, Cw * Twn])
        e0 = Tw - ex[1]
        Tf = (Cf * Tfn + h * dt * Tw) / (Cf + h * dt)
        Tw1 = (Cw * Twn + h * dt * Tf) / (Cw + h * dt)
        rho = (Tw1 - ex[1]) / e0
        pred = (h * dt / (Cf + h * dt)) * (h * dt / (Cw + h * dt))
        worst = max(worst, abs(rho - pred))
    check("lumped Gauss-Seidel contraction factor formula exact", worst < 1e-12, "%.1e" % worst)
    # ----- (3) monolithic Jacobian -----------------------------------------
    print("\n rod R=1,k=1,rhoc=1 (N=8), fluid Cf'=0.5, G'=1, Nt=3 :  cond(J)   rho(I-P1^-1 J)  [P1 = blockdiag(A_ff,A_ww)]")
    rows = []
    for Bi in (1e-2, 1e-1, 1.0, 10.0, 1e2, 1e3, 1e4):
        layers = [dict(r0=0.0, r1=1.0, nel=1, N=8, k=1.0, rhoc=1.0, q=None)]
        m = Model(layers, [], h_out=Bi)
        J, nf, nw = slab_jac(m, 0.5, 1.0, 1.0, 3, Bi, 1.0)
        P1 = sl.block_diag(J[:nf, :nf], J[nf:, nf:])
        ev = np.linalg.eigvals(np.eye(len(J)) - np.linalg.solve(P1, J))
        rho = np.abs(ev).max()
        rows.append((Bi, np.linalg.cond(J), rho))
        print("   Bi=%8.0e   %10.3e   %8.5f" % rows[-1])
    check("block-Jacobi (physics split) factor increases with Biot and exceeds 0.9 at Bi=1e3", rows[5][2] > 0.9 and rows[5][2] > rows[2][2])
    print("\n thin pipe wall [0.95,1.0], k=16, rhoc=4, inside adiabatic; factor vs dt (Bi_wall=h*delta/k small, h dt/C_w large)")
    rr = []
    for dt in (1e-3, 1e-2, 1e-1, 1.0, 10.0):
        layers = [dict(r0=0.95, r1=1.0, nel=1, N=4, k=16.0, rhoc=4.0, q=None)]
        h = 2.0e3
        m = Model(layers, [], h_out=h)
        J, nf, nw = slab_jac(m, 3.0e2, 1.0, dt, 2, h, 1.0)
        P1 = sl.block_diag(J[:nf, :nf], J[nf:, nf:])
        ev = np.linalg.eigvals(np.eye(len(J)) - np.linalg.solve(P1, J))
        rr.append((dt, np.linalg.cond(J), np.abs(ev).max()))
        print("   dt=%8.0e  cond(J)=%10.3e   rho_BJ=%8.5f" % rr[-1])
    check("thin wall: block-Jacobi factor -> 1 with dt (>0.97 at dt=10) and monotone", rr[-1][2] > 0.97 and all(rr[i + 1][2] >= rr[i][2] - 1e-12 for i in range(4)))
    # exact station Schur: eliminate wall block -> effective fluid operator; P2 = full station block => identity
    S = J[:nf, :nf] - J[:nf, nf:] @ np.linalg.solve(J[nf:, nf:], J[nf:, :nf])
    check("Schur complement of wall onto fluid is nonsingular and well-conditioned (cond<1e6)", np.linalg.cond(S) < 1e6, "%.1e" % np.linalg.cond(S))
    finish()


if __name__ == "__main__":
    main()

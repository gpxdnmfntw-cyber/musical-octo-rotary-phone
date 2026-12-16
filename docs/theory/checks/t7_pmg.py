"""T7 checks, Section 5: p-multigrid through the hierarchical Chebyshev basis.

  Prop 5.1  with prolongation P = zero padding of Chebyshev coefficients and restriction R = Pi_Nc (unweighted
            L2 projection, i.e. Galerkin testing with V_Nc):  R l^pm_N = l^pm_Nc,  R D_N P = D_Nc,
            R L_tau,N P = L_tau,Nc; hence for constant coefficients the Galerkin coarse operator R J_N P is the
            degree-Nc discretization itself (rediscretization == Galerkin). For Nc = 0 it is the implicit
            upwind finite-volume operator.
  Rem  5.2  Chebyshev truncation as restriction (R = P^T) is a Petrov-Galerkin choice: R l_N != l_Nc, the
            coarse operator is not a DG operator and the coarse correction does not preserve the element mean.
  Prop 5.3  trace-transfer map of one element (inflow trace -> outflow trace, in tau-coefficients): all N+1
            singular values / eigenvalue moduli tend to 1 as CFL -> infinity, so all N+1 tau-modes propagate;
            a coarse space with N_c < N in tau cannot represent them (tau must not be coarsened).
  Sanity    two-level cycle with N_c = N is an exact solve.
"""
import numpy as np
from t1_common import check, finish, leg_proj_matrix, int_T
from t7_common import Ops, Slab, Advection, Euler, project_state, PMG, prec_block_jacobi, make_slab

rng = np.random.default_rng(4)
print("== Prop 5.1: Galerkin coarse operator == rediscretization (constant coefficients)")
for N in (2, 4, 7):
    for Nc in range(1, N):
        of, oc = Ops(N), Ops(Nc)
        P = np.eye(N + 1)[:, :Nc + 1]
        R = leg_proj_matrix(N, Nc)
        d = max(np.abs(R @ of.lp - oc.lp).max(), np.abs(R @ of.lm - oc.lm).max(),
                np.abs(R @ of.D @ P - oc.D).max(), np.abs(R @ of.Lt @ P - oc.Lt).max(),
                np.abs(R @ P - np.eye(Nc + 1)).max())
        if Nc in (1, N - 1):
            check(f"N={N} -> Nc={Nc}: R l = l_c, R D P = D_c, R L_tau P = L_tau,c, R P = I ({d:.1e})", d < 1e-11)
ph = Euler()
const = lambda x, t: np.array([1 + 0 * x, 0.3 + 0 * x, 1 / (1.4 * 0.4) + 0.045 + 0 * x])
for flux in ("roe", "rusanov"):
    N, Nc, K, dt = 4, 2, 5, 0.8
    slf = Slab(ph, N, K, dt, project_state(const, ph, N, K, dt), M=2 * N + 1, flux=flux)
    slc = Slab(ph, Nc, K, dt, project_state(const, ph, Nc, K, dt), M=2 * Nc + 1, flux=flux)
    slf.jacobian(), slc.jacobian()
    mg = PMG(slf, Nc, prec_block_jacobi(slf), coarsen_time=True)
    d = max(np.abs(mg.Cd - slc.Bd).max(), np.abs(mg.Cl - slc.Bl).max(), np.abs(mg.Cu - slc.Bu).max())
    check(f"Euler uniform state, {flux}: R J_4 P == J_2 assembled independently ({d:.1e})", d < 1e-11)
# N_c = 0: implicit upwind finite volumes (scaled by dt/2): 1/2 + nu a / 2 on the diagonal, -nu a / 2 to the left
N, K, dt = 3, 4, 0.6
pa = Advection(1.0)
sl = Slab(pa, N, K, dt, project_state(lambda x, t: np.array([np.sin(x)]), pa, N, K, dt), flux="roe")
sl.jacobian()
mg = PMG(sl, 0, prec_block_jacobi(sl), coarsen_time=True)
d = max(abs(mg.Cd[1, 0, 0] - (0.5 + sl.nu / 2)), abs(mg.Cl[1, 0, 0] + sl.nu / 2), abs(mg.Cu[1, 0, 0]))
check(f"N_c = 0: Galerkin coarse operator is backward-Euler upwind FV, (1/2)(1 + nu a), -(1/2) nu a ({d:.1e})", d < 1e-12)

print("== Rem 5.2: Chebyshev truncation as restriction")
for N, Nc in ((4, 1), (6, 2)):
    of, oc = Ops(N), Ops(Nc)
    Rt = np.eye(N + 1)[:Nc + 1]
    d = np.abs(Rt @ of.lp - oc.lp).max()
    mf, mc = int_T(N) @ of.lp, int_T(Nc) @ (Rt @ of.lp)
    check(f"N={N} -> {Nc}: truncation gives R l^+_N != l^+_Nc (defect {d:.2f}); integral of the lifted face term "
          f"{mf:.3f} -> {mc:.3f} (should stay 1)", d > 0.1 and abs(mf - 1) < 1e-12 and abs(mc - 1) > 0.05)

print("== Prop 5.3: trace-transfer map T(CFL) of one upwind element: inflow trace -> outflow trace")
print("    N  CFL | moduli of the eigenvalues of T (sorted)")
for N in (2, 4):
    op = Ops(N)
    n1 = N + 1
    I = np.eye(n1)
    last = {}
    for cfl in (0.1, 1.0, 16.0, 256.0, 4096.0):
        B = np.kron(op.Lt, I) + cfl * np.kron(I, op.Lt)                 # element operator (xi-operator = L)
        T = np.kron(I, op.one[None, :]) @ np.linalg.solve(B, cfl * np.kron(I, op.lm[:, None]))
        ev = np.sort(np.abs(np.linalg.eigvals(T)))
        last[cfl] = ev
        print(f"   {N:2d} {cfl:6g} | " + " ".join(f"{e:.3f}" for e in ev))
    check(f"N={N}: all N+1 moduli -> 1 as CFL -> inf (min modulus {last[4096.0].min():.3f} at CFL 4096, "
          f"{last[0.1].max():.3f} max at CFL 0.1)", last[4096.0].min() > 0.9 and last[0.1].max() < 0.5)

print("== Sanity: two-level cycle with N_c = N (identity transfers) is exact")
sl = make_slab("euler", 3, 6, 16.0, 0.1, flux="roe", M=7)
mg = PMG(sl, 3, prec_block_jacobi(sl), coarsen_time=True)
v = rng.standard_normal(sl.K * sl.b)
x = mg(v)
d = np.linalg.norm(sl.matvec(x) - v) / np.linalg.norm(v)
check(f"residual after one cycle {d:.1e}", d < 1e-9)
finish()

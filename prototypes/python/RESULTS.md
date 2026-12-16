# P0 results: Python reference prototype of space-time Chebyshev DG

Reference numbers for the C++ implementation (L0-D). All numbers below are produced by the scripts in this
directory (single-threaded NumPy/SciPy, double precision); raw data of the convergence study is in
`results_convergence.json`. Reproduce with

```
python3 -m venv /tmp/p0venv && /tmp/p0venv/bin/pip install -r requirements.txt
cd prototypes/python
python selfcheck.py                 # ~30 s, exit status 0 iff all expected properties hold
python run_time_ode.py              # section 2
python run_convergence.py --pad     # section 3 (~4 min on 4 cores)
python run_temporal.py              # section 4
python run_solver_stats.py          # section 5 (slow: dense LU + unpreconditioned GMRES)
```

## 1. What is implemented (`stdg1d.py`)

Periodic scalar law q_t + f(q)_x = 0 on [0,1], elements x = x_i + (dx/2) xi, slabs t = t^n + (dt/2)(1+tau),
one time element per slab. Trial space: tensor Chebyshev T_a(xi) T_b(tau), a,b <= N; unknowns are the nodal
values at the tensor CGL grid, `Q[e, j(tau), k(xi)]`, node index 0 <-> +1 and N <-> -1 (xi_k = cos(pi k/N)).
Nodal <-> Chebyshev-coefficient maps and the derivative use a DCT-I (`scipy.fft.dct`).

Slab residual (exactly the form of the task statement; every term lies in P_N x P_N, so it is imposed at the CGL nodes,
which is equivalent to testing with all Legendre P_a(xi) P_b(tau)):

    d_tau q + l-_tau (q(.,-1) - qprev(.,+1))
      + (dt/dx) [ d_xi I_N f(q) + l+_xi D-_(i+1/2)(tau) + l-_xi D+_(i-1/2)(tau) ] = 0,
    D- = G - f(qL),  D+ = f(qR) - G,  G = Rusanov,   l+- = sum_j (2j+1)/2 (+-1)^j P_j  (converted to Chebyshev).

The fluctuations are evaluated at the tau CGL nodes. Verified in `selfcheck.py`: int v l+- = v(+-1) for v in P_N,
DCT round trip, spectral derivative, complex-step Jacobian vs finite differences.

* Jacobian: exact, by complex-step differentiation of the residual (|.| and max in Rusanov are written analytically for
  complex arguments), assembled by graph colouring (an element influences only itself and its two neighbours; `ncol`
  = smallest divisor of Ne that is >= 3), `(N+1)^2 * ncol` batched residual evaluations.
* Newton: initial guess = previous end trace extended constant in tau; backtracking line search (not instrumented, so I cannot say how often it triggered); stop when RMS residual < 1e-12.
* Linear solvers for the Newton step: `dense` (LU of the exact Jacobian; small cases), `sparse` (sparse LU of the *same* matrix;
  used for the large convergence runs because dense LU of 1600+ unknowns was too slow on the shared machine; agreement
  with `dense` to round-off is checked in `selfcheck.py`), and `gmres` (scipy, matrix-free exact J v by complex step,
  relative tolerance 1e-10 on the (left-)preconditioned residual, restart 60) optionally with the element-block-Jacobi preconditioner
  (inverse of the (N+1)^2 x (N+1)^2 diagonal element blocks of J, recomputed every Newton step).
* Problems: advection a=1, u0 = sin(2 pi x) + 0.3 cos(4 pi x), T=1, amax=1;
  Burgers u0 = 0.5 + 0.25 sin(2 pi x), T=0.3 (shock time 1/(0.25 * 2 pi) = 0.64, so smooth), amax = 0.75,
  exact solution by characteristics. CFL = amax dt/dx; dt = T/ceil(T amax/(CFL dx)), i.e. actual CFL <= nominal.
  L2 error of the polynomial trace at tau=+1 against the exact solution, Gauss quadrature with N+8 points per element.
* Optional `pad=M`: nonlinear terms evaluated at M Gauss points per direction and L2(Legendre)-projected back onto P_N
  (over-integration / dealiasing, PLAN open item). `pad_mode='galerkin'` follows T1 Prop 2.3 (d_xi f = f'(q) q_xi pointwise, Pi_N last, exact flux traces); `pad_mode='project_first'` projects f first and uses the traces of the projected flux.
  Both are algebraically identical (difference of residuals 3e-14, checked), see section 6.

## 2. Time-DG endpoint (y' = lambda y, and y' = -y^2)

Same operators as the PDE slab (`time_dg_step`, `time_dg_ode`). The slab end value of y' = lambda y equals the
Pade approximant R_(N,N+1)(z), z = lambda dt, to rounding (column 2); the rational series check (exact arithmetic) shows R_(N,N+1) agrees
with exp(z) through z^(2N+1) (column 3), so the global slab-end order is 2N+1 (column 4: observed).

#### Linear ODE y' = lambda y: slab-end value equals Pade (N, N+1)

| N | max abs diff DG-step vs Pade(N,N+1) at z=-1.3, 0.7i-2 | exact through z^k (rational check) | observed global order (T=1, lambda=-2) |
|---|---|---|---|
| 1 | 2.8e-16 | 3 (= 2N+1 = 3) | 2.96, 2.89, 2.92 |
| 2 | 4.4e-16 | 5 (= 2N+1 = 5) | 4.95, 4.93, 4.95 |
| 3 | 1.1e-15 | 7 (= 2N+1 = 7) | 6.96, 6.94, 6.96 |
| 4 | 1.1e-15 | 9 (= 2N+1 = 9) | 8.97, 8.95 |
| 5 | 6.7e-16 | 11 (= 2N+1 = 11) | 10.97 |

#### Nonlinear ODE y' = -y^2, y(0)=1, T=2 (exact 1/3)

| N | scheme | errors at 1,2,4,8,16 steps | observed orders |
|---|---|---|---|
| 1 | CGL collocation | 6.0e-02, 1.2e-02, 3.0e-03, 7.4e-04, 1.9e-04 | 2.28, 2.07, 1.99, 1.98 |
| 1 | padded, M=2 Gauss | 1.5e-02, 2.2e-03, 3.1e-04, 4.1e-05, 5.3e-06 | 2.72, 2.84, 2.93, 2.97 |
| 2 | CGL collocation | 7.1e-03, 6.5e-04, 4.9e-05, 3.3e-06, 2.1e-07 | 3.45, 3.73, 3.89, 3.96 |
| 2 | padded, M=3 Gauss | 7.0e-05, 2.9e-06, 8.7e-08, 1.9e-09, 3.6e-11 | 4.60, 5.05, 5.49, 5.75 |
| 3 | CGL collocation | 2.0e-03, 1.7e-04, 1.3e-05, 8.3e-07, 5.3e-08 | 3.56, 3.79, 3.91, 3.96 |
| 3 | padded, M=4 Gauss | 4.4e-06, 7.8e-08, 7.8e-10, 4.9e-12, 2.3e-14 | 5.84, 6.64, 7.32 |
| 4 | CGL collocation | 2.7e-04, 9.0e-06, 2.1e-07, 3.7e-09, 6.1e-11 | 4.90, 5.45, 5.79, 5.93 |
| 4 | padded, M=5 Gauss | 3.0e-07, 2.2e-09, 7.4e-12, 1.3e-14, 1.7e-16 | 7.10, 8.21 |
| 5 | CGL collocation | 3.7e-05, 1.2e-06, 2.6e-08, 4.7e-10, 7.7e-12 | 4.97, 5.49, 5.80, 5.93 |
| 5 | padded, M=6 Gauss | 2.1e-08, 6.3e-11, 7.3e-14, 1.7e-16, 5.6e-17 | 8.37, 9.76 |

Finding (confirmed independently by T1, issue #6): **order 2N+1 holds only when the right-hand side is integrated exactly.**
With the nonlinearity collocated at the CGL nodes the slab-end order drops to N+1 (N odd) / N+2 (N even);
with M = N+1 Gauss points (exact projection for the quadratic y^2) the order is restored (asymptotically 2N+1; the
tabulated errors are still pre-asymptotic for N >= 3 and hit round-off at ~1e-14).

## 3. Spatial convergence (L2 error at final time vs h)

Columns give `Ne: error (observed order from the previous mesh)`; last column = number of slabs on the finest mesh.
All 216 runs converged (0 Newton failures, at most 5 Newton steps per slab; Newton steps per slab: advection 1,
Burgers 2-3 at CFL 0.5 and 3-4 at CFL 2 and 10).

**advection, CFL 0.5, CGL collocation**

| N | mesh 1: err (order) | mesh 2: err (order) | mesh 3: err (order) | mesh 4: err (order) | slabs at finest |
|---|---|---|---|---|---|
| 1 | 16: 3.23e-02 | 32: 6.37e-03 (2.34) | 64: 1.34e-03 (2.25) | 128: 3.04e-04 (2.14) | 256 |
| 2 | 16: 5.75e-04 | 32: 6.85e-05 (3.07) | 64: 8.50e-06 (3.01) | 128: 1.06e-06 (3.00) | 256 |
| 3 | 8: 4.41e-04 | 16: 2.60e-05 (4.09) | 32: 1.61e-06 (4.01) | 64: 1.01e-07 (4.00) | 128 |
| 4 | 8: 3.32e-05 | 16: 1.02e-06 (5.03) | 32: 3.03e-08 (5.07) | 64: 9.28e-10 (5.03) | 128 |
| 5 | 4: 3.65e-05 | 8: 2.08e-06 (4.13) | 16: 3.33e-08 (5.96) | 32: 5.18e-10 (6.00) | 64 |
| 6 | 4: 2.06e-05 | 8: 1.14e-07 (7.49) | 16: 8.75e-10 (7.03) | 32: 6.85e-12 (7.00) | 64 |

**advection, CFL 2, CGL collocation**

| N | mesh 1: err (order) | mesh 2: err (order) | mesh 3: err (order) | mesh 4: err (order) | slabs at finest |
|---|---|---|---|---|---|
| 1 | 16: 1.13e-01 | 32: 2.19e-02 (2.36) | 64: 3.39e-03 (2.69) | 128: 5.51e-04 (2.62) | 64 |
| 2 | 16: 3.36e-03 | 32: 1.35e-04 (4.64) | 64: 9.33e-06 (3.85) | 128: 1.07e-06 (3.13) | 64 |
| 3 | 8: 4.21e-03 | 16: 5.44e-05 (6.27) | 32: 1.73e-06 (4.97) | 64: 1.01e-07 (4.10) | 32 |
| 4 | 8: 1.41e-04 | 16: 1.01e-06 (7.12) | 32: 2.96e-08 (5.10) | 64: 9.25e-10 (5.00) | 32 |
| 5 | 4: 2.97e-03 | 8: 3.44e-06 (9.76) | 16: 3.06e-08 (6.81) | 32: 4.80e-10 (6.00) | 16 |
| 6 | 4: 2.03e-04 | 8: 1.16e-07 (10.77) | 16: 8.54e-10 (7.08) | 32: 6.69e-12 (7.00) | 16 |

**advection, CFL 10, CGL collocation**

| N | mesh 1: err (order) | mesh 2: err (order) | mesh 3: err (order) | mesh 4: err (order) | slabs at finest |
|---|---|---|---|---|---|
| 1 | 16: 6.12e-01 | 32: 2.86e-01 (1.10) | 64: 1.26e-01 (1.18) | 128: 3.00e-02 (2.07) | 13 |
| 2 | 16: 2.79e-01 | 32: 6.09e-02 (2.19) | 64: 5.87e-03 (3.37) | 128: 3.00e-04 (4.29) | 13 |
| 3 | 8: 3.58e-01 | 16: 1.29e-01 (1.47) | 32: 4.04e-03 (5.00) | 64: 1.02e-04 (5.31) | 7 |
| 4 | 8: 2.99e-01 | 16: 2.76e-02 (3.44) | 32: 1.34e-04 (7.69) | 64: 1.04e-06 (7.01) | 7 |
| 5 | 4: 2.11e-01 | 8: 2.11e-01 (0.00) | 16: 2.98e-03 (6.15) | 32: 2.87e-06 (10.02) | 4 |
| 6 | 4: 1.04e-01 | 8: 1.04e-01 (-0.00) | 16: 2.02e-04 (9.00) | 32: 4.32e-08 (12.19) | 4 |

**burgers, CFL 0.5, CGL collocation**

| N | mesh 1: err (order) | mesh 2: err (order) | mesh 3: err (order) | mesh 4: err (order) | slabs at finest |
|---|---|---|---|---|---|
| 1 | 16: 4.47e-03 | 32: 1.17e-03 (1.93) | 64: 2.98e-04 (1.97) | 128: 7.50e-05 (1.99) | 58 |
| 2 | 16: 2.58e-04 | 32: 3.45e-05 (2.90) | 64: 4.44e-06 (2.96) | 128: 5.60e-07 (2.99) | 58 |
| 3 | 8: 3.52e-04 | 16: 3.04e-05 (3.54) | 32: 2.05e-06 (3.89) | 64: 1.33e-07 (3.95) | 29 |
| 4 | 8: 7.81e-05 | 16: 3.47e-06 (4.49) | 32: 1.34e-07 (4.69) | 64: 4.31e-09 (4.96) | 29 |
| 5 | 4: 6.32e-04 | 8: 1.76e-05 (5.16) | 16: 5.69e-07 (4.95) | 32: 8.91e-09 (6.00) | 15 |
| 6 | 4: 2.40e-04 | 8: 4.89e-06 (5.62) | 16: 6.94e-08 (6.14) | 32: 7.26e-10 (6.58) | 15 |

**burgers, CFL 2, CGL collocation**

| N | mesh 1: err (order) | mesh 2: err (order) | mesh 3: err (order) | mesh 4: err (order) | slabs at finest |
|---|---|---|---|---|---|
| 1 | 16: 7.37e-03 | 32: 1.94e-03 (1.93) | 64: 4.70e-04 (2.04) | 128: 1.21e-04 (1.96) | 15 |
| 2 | 16: 4.92e-04 | 32: 4.60e-05 (3.42) | 64: 4.79e-06 (3.26) | 128: 5.76e-07 (3.05) | 15 |
| 3 | 8: 9.16e-04 | 16: 6.46e-05 (3.83) | 32: 3.63e-06 (4.15) | 64: 2.11e-07 (4.11) | 8 |
| 4 | 8: 2.16e-04 | 16: 8.22e-06 (4.71) | 32: 1.95e-07 (5.40) | 64: 4.86e-09 (5.33) | 8 |
| 5 | 4: 6.38e-04 | 8: 5.33e-05 (3.58) | 16: 9.84e-07 (5.76) | 32: 9.62e-09 (6.68) | 4 |
| 6 | 4: 2.39e-04 | 8: 1.34e-05 (4.16) | 16: 1.07e-07 (6.97) | 32: 7.60e-10 (7.14) | 4 |

**burgers, CFL 10, CGL collocation**

| N | mesh 1: err (order) | mesh 2: err (order) | mesh 3: err (order) | mesh 4: err (order) | slabs at finest |
|---|---|---|---|---|---|
| 1 | 16: 1.55e-02 | 32: 1.38e-02 (0.17) | 64: 4.39e-03 (1.65) | 128: 1.97e-03 (1.15) | 3 |
| 2 | 16: 3.06e-03 | 32: 3.04e-03 (0.01) | 64: 3.81e-04 (3.00) | 128: 8.82e-05 (2.11) | 3 |
| 3 | 8: 9.16e-04 | 16: 8.36e-04 (0.13) | 32: 8.37e-04 (-0.00) | 64: 5.96e-05 (3.81) | 2 |
| 4 | 8: 2.16e-04 | 16: 2.29e-04 (-0.08) | 32: 2.29e-04 (-0.00) | 64: 7.84e-06 (4.87) | 2 |
| 5 | 4: 6.38e-04 | 8: 5.33e-05 (3.58) | 16: 5.53e-05 (-0.05) | 32: 5.54e-05 (-0.00) | 1 |
| 6 | 4: 2.39e-04 | 8: 1.34e-05 (4.16) | 16: 1.25e-05 (0.10) | 32: 1.25e-05 (-0.00) | 1 |

**burgers, CFL 0.5, padded nonlinearity (M = floor(3N/2)+1 Gauss points)**

| N | mesh 1: err (order) | mesh 2: err (order) | mesh 3: err (order) | mesh 4: err (order) | slabs at finest |
|---|---|---|---|---|---|
| 1 | 16: 3.50e-03 | 32: 8.83e-04 (1.99) | 64: 2.21e-04 (2.00) | 128: 5.53e-05 (2.00) | 58 |
| 2 | 16: 1.99e-04 | 32: 2.58e-05 (2.95) | 64: 3.32e-06 (2.96) | 128: 4.21e-07 (2.98) | 58 |
| 3 | 8: 3.02e-04 | 16: 1.72e-05 (4.13) | 32: 1.39e-06 (3.63) | 64: 9.01e-08 (3.95) | 29 |
| 4 | 8: 3.83e-05 | 16: 3.07e-06 (3.64) | 32: 8.69e-08 (5.14) | 64: 2.83e-09 (4.94) | 29 |
| 5 | 4: 4.63e-04 | 8: 1.44e-05 (5.00) | 16: 2.38e-07 (5.92) | 32: 5.95e-09 (5.32) | 15 |
| 6 | 4: 1.77e-04 | 8: 3.31e-06 (5.74) | 16: 5.44e-08 (5.92) | 32: 4.20e-10 (7.02) | 15 |

**burgers, CFL 2, padded nonlinearity (M = floor(3N/2)+1 Gauss points)**

| N | mesh 1: err (order) | mesh 2: err (order) | mesh 3: err (order) | mesh 4: err (order) | slabs at finest |
|---|---|---|---|---|---|
| 1 | 16: 4.67e-03 | 32: 1.05e-03 (2.15) | 64: 2.38e-04 (2.14) | 128: 5.74e-05 (2.05) | 15 |
| 2 | 16: 2.46e-04 | 32: 2.69e-05 (3.19) | 64: 3.33e-06 (3.01) | 128: 4.21e-07 (2.98) | 15 |
| 3 | 8: 4.15e-04 | 16: 2.09e-05 (4.31) | 32: 1.41e-06 (3.90) | 64: 9.01e-08 (3.96) | 8 |
| 4 | 8: 6.96e-05 | 16: 3.29e-06 (4.40) | 32: 8.72e-08 (5.24) | 64: 2.84e-09 (4.94) | 8 |
| 5 | 4: 4.64e-04 | 8: 1.93e-05 (4.58) | 16: 2.69e-07 (6.17) | 32: 5.96e-09 (5.50) | 4 |
| 6 | 4: 1.77e-04 | 8: 4.34e-06 (5.35) | 16: 5.68e-08 (6.26) | 32: 4.20e-10 (7.08) | 4 |

**burgers, CFL 10, padded nonlinearity (M = floor(3N/2)+1 Gauss points)**

| N | mesh 1: err (order) | mesh 2: err (order) | mesh 3: err (order) | mesh 4: err (order) | slabs at finest |
|---|---|---|---|---|---|
| 1 | 16: 1.05e-02 | 32: 9.25e-03 (0.19) | 64: 2.29e-03 (2.01) | 128: 8.42e-04 (1.44) | 3 |
| 2 | 16: 1.56e-03 | 32: 1.55e-03 (0.01) | 64: 1.44e-04 (3.43) | 128: 2.71e-05 (2.40) | 3 |
| 3 | 8: 4.15e-04 | 16: 2.93e-04 (0.51) | 32: 2.92e-04 (0.00) | 64: 1.20e-05 (4.61) | 2 |
| 4 | 8: 6.96e-05 | 16: 6.00e-05 (0.21) | 32: 6.00e-05 (0.00) | 64: 1.22e-06 (5.62) | 2 |
| 5 | 4: 4.64e-04 | 8: 1.93e-05 (4.58) | 16: 1.29e-05 (0.58) | 32: 1.29e-05 (-0.00) | 1 |
| 6 | 4: 1.77e-04 | 8: 4.34e-06 (5.35) | 16: 2.90e-06 (0.58) | 32: 2.90e-06 (0.00) | 1 |

Conservation: over all 216 runs the largest |sum_e dx int q(tau=+1) - same at t=0| is **2.0e-15** (limited by the Newton
residual tolerance, not by the scheme: the discrete telescoping argument holds exactly for polynomial integrands, including the padded variants).
Energy int q^2/2 dx for Burgers is non-increasing before the shock (Rusanov dissipation), except for tiny increases
of up to +1.8e-10 for the *collocated* scheme at N=5,6 on very coarse meshes (largest: N=6, Ne=8; the padded variant never shows
this beyond round-off). I read this as a small aliasing effect; the collocated scheme is not provably entropy stable.

### Interpretation (including deviations from N+1)

* **CFL 0.5 (and 2 asymptotically):** observed orders on the finest pair are N+1 to within 0.15 except where noted:
  advection 2.14, 3.00, 4.00, 5.03, 6.00, 7.00 (N=1..6; N=1 is slightly above 2 and decreasing from 2.34); Burgers 1.99, 2.99, 3.95,
  4.96, 6.00 for N=1..5. Burgers N=6 shows 6.58 on the finest pair (not yet asymptotic: the error is 7e-10 and coarse-mesh orders
  were 5.6, 6.1, 6.6, i.e. still converging towards 7 from below the expected curve; I did not refine further).
* **CFL 2:** orders on coarse meshes are *larger* than N+1 (advection N=5,6: 9.8, 10.8; Burgers N=4: 5.4) because the error is
  dominated by the time error, which is of order 2N+1 (advection) or N+1/N+2 (Burgers, collocated) in dt ~ h with a large constant, and is
  therefore overtaken by the spatial error as the mesh is refined; the last pairs approach N+1 from above (advection 2.62, 3.13, 4.10, 5.00, 6.00, 7.00).
  For Burgers N=3,4 the finest-pair orders 4.11 and 5.33 are still above N+1 for this reason.
* **CFL 10 is not an asymptotic study.** With T fixed, CFL 10 means 1 to 13 slabs on the whole run (see last column), so the error is dominated by
  how well a *single* degree-N polynomial in tau resolves the solution over a slab. Burgers errors literally plateau as h is refined
  (e.g. N=3: 8.4e-4, 8.4e-4 for Ne=16, 32; N=6: 1.25e-5 for Ne=16, 32) while the number of slabs is constant (1 or 2). This plateau is the time error of the slab, independent of h,
  and it is lower for the padded variant (2.9e-4 / 2.9e-6) but still a plateau. Orders only become meaningful once
  the number of slabs grows (finest meshes: advection N=3: 5.31 and N=4: 7.01 decreasing towards N+1 as time error is
  overtaken). Section 4 isolates the time error properly. The scheme is stable and Newton converges at CFL 10, with no accuracy loss
  relative to what a degree-N-in-time polynomial can represent.

## 4. Temporal convergence of the PDE (fixed Ne = 32, number of slabs varied)

Max-norm difference to a 64-slab run on the same mesh (so the spatial error cancels). Orders are unreliable once
the difference reaches ~1e-11 (reference floor).

| problem | N | Ne | nonlinearity | max-norm diff to 64-slab reference at 2,4,8,16 slabs | observed orders |
|---|---|---|---|---|---|
| advection | 1 | 32 | linear | 1.0e+00, 5.5e-01, 1.7e-01, 2.8e-02 | 0.91, 1.71, 2.62 |
| advection | 2 | 32 | linear | 5.0e-01, 9.3e-02, 4.7e-03, 1.6e-04 | 2.43, 4.31, 4.87 |
| advection | 3 | 32 | linear | 1.9e-01, 5.8e-03, 5.9e-05, 4.9e-07 | 5.04, 6.63, 6.91 |
| burgers | 1 | 32 | CGL collocation | 1.2e-02, 2.9e-03, 6.9e-04, 1.5e-04 | 2.03, 2.05, 2.19 |
| burgers | 1 | 32 | padded M=2 | 6.9e-03, 1.4e-03, 1.9e-04, 2.3e-05 | 2.27, 2.90, 3.06 |
| burgers | 2 | 32 | CGL collocation | 1.5e-03, 1.2e-04, 7.1e-06, 4.2e-07 | 3.67, 4.05, 4.08 |
| burgers | 2 | 32 | padded M=4 | 6.0e-04, 3.5e-05, 1.3e-06, 4.3e-08 | 4.11, 4.69, 4.95 |
| burgers | 3 | 32 | CGL collocation | 2.6e-04, 1.3e-05, 7.3e-07, 4.4e-08 | 4.31, 4.18, 4.06 |
| burgers | 3 | 32 | padded M=5 | 5.3e-05, 1.1e-06, 2.4e-08, 6.5e-10 | 5.56, 5.54, 5.22 |
| burgers | 4 | 32 | CGL collocation | 3.8e-05, 7.6e-07, 1.3e-08, 2.1e-10 | 5.64, 5.88, 5.97 |
| burgers | 4 | 32 | padded M=7 | 6.1e-06, 4.2e-08, 2.0e-10, 5.7e-12 | 7.17, 7.72, 5.14 |

Linear advection: slab-end time order 2N+1 (N=3: 6.91, N=2: 4.87 -> 5; N=1: 2.62 -> 3). Burgers with CGL collocation: ~N+1 (N=1: 2.2, N=3: 4.1)
or ~N+2 (N=2: 4.1, N=4: 5.97), exactly as in the ODE; padded nonlinearity gives clearly higher orders
(N=1: 3.06, N=2: 4.95, N=3: 5.2 -> 7 not yet reached, N=4: 7.2-7.7). The 2N+1 time order for nonlinear problems therefore needs over-integration.

## 5. Newton and GMRES iteration counts (Ne = 16 unless stated)

Counts are linear-solver iterations per Newton step (mean / max over all Newton steps in the run), tolerance 1e-10 relative, restart 60 (so counts can exceed the
dimension, which is 64 .. 784 here; a count is the total over restart cycles); no solve hit the iteration cap. The last column is the max abs difference of the final trace from the
dense-LU solution (so inexact solves do not change the answer beyond 1.2e-11).

| problem | N | Ne | CFL | slabs | Newton its/slab | GMRES its/Newton step (mean / max), no precond | with block-Jacobi | max abs diff vs dense (none / BJ) |
|---|---|---|---|---|---|---|---|---|
| advection | 1 | 16 | 0.5 | 32 | 1.00 | 17.1 / 33 | 9.0 / 9 | 1.8e-12 / 6.7e-16 |
| advection | 2 | 16 | 0.5 | 32 | 1.00 | 34.6 / 55 | 10.0 / 10 | 2.6e-12 / 4.8e-12 |
| advection | 3 | 16 | 0.5 | 32 | 1.00 | 60.8 / 83 | 9.5 / 10 | 4.7e-15 / 5.1e-15 |
| advection | 4 | 16 | 0.5 | 32 | 1.00 | 77.7 / 107 | 9.0 / 10 | 3.4e-15 / 3.3e-15 |
| advection | 5 | 16 | 0.5 | 32 | 1.00 | 86.6 / 114 | 8.5 / 9 | 4.2e-15 / 4.0e-15 |
| advection | 6 | 16 | 0.5 | 32 | 1.00 | 103.8 / 130 | 8.5 / 9 | 2.2e-15 / 2.6e-15 |
| advection | 1 | 16 | 2 | 8 | 1.00 | 35.9 / 57 | 9.0 / 9 | 2.8e-15 / 1.8e-15 |
| advection | 2 | 16 | 2 | 8 | 1.00 | 85.6 / 154 | 13.0 / 13 | 1.1e-15 / 1.4e-15 |
| advection | 3 | 16 | 2 | 8 | 1.00 | 194.9 / 223 | 13.5 / 15 | 3.2e-15 / 3.2e-15 |
| advection | 4 | 16 | 2 | 8 | 1.00 | 246.6 / 274 | 11.5 / 12 | 4.1e-15 / 3.4e-15 |
| advection | 5 | 16 | 2 | 8 | 1.00 | 282.9 / 299 | 11.5 / 13 | 6.2e-15 / 6.8e-15 |
| advection | 6 | 16 | 2 | 8 | 1.00 | 329.6 / 350 | 11.5 / 13 | 8.7e-15 / 8.2e-15 |
| advection | 1 | 16 | 10 | 2 | 1.00 | 69.8 / 120 | 21.0 / 33 | 4.4e-16 / 4.4e-16 |
| advection | 2 | 16 | 10 | 2 | 1.00 | 335.8 / 588 | 27.5 / 41 | 2.0e-15 / 2.0e-15 |
| advection | 3 | 16 | 10 | 2 | 1.00 | 817.0 / 892 | 27.0 / 37 | 6.6e-15 / 6.8e-15 |
| advection | 4 | 16 | 10 | 2 | 1.00 | 1103.5 / 1127 | 28.2 / 36 | 4.2e-15 / 4.1e-15 |
| advection | 5 | 16 | 10 | 2 | 1.00 | 1416.8 / 1452 | 33.2 / 35 | 7.2e-15 / 7.1e-15 |
| advection | 6 | 16 | 10 | 2 | 1.00 | 1653.0 / 1671 | 31.0 / 32 | 5.6e-15 / 5.7e-15 |
| burgers | 1 | 16 | 0.5 | 8 | 3.00 | 33.9 / 35 | 10.9 / 11 | 1.1e-16 / 1.1e-16 |
| burgers | 2 | 16 | 0.5 | 8 | 3.00 | 46.8 / 51 | 10.0 / 11 | 2.2e-16 / 2.2e-16 |
| burgers | 3 | 16 | 0.5 | 8 | 3.00 | 54.6 / 59 | 9.8 / 10 | 4.4e-16 / 6.7e-16 |
| burgers | 4 | 16 | 0.5 | 8 | 3.00 | 61.7 / 72 | 9.3 / 10 | 8.9e-16 / 4.4e-16 |
| burgers | 5 | 16 | 0.5 | 8 | 3.00 | 72.2 / 79 | 9.0 / 10 | 6.7e-16 / 5.6e-16 |
| burgers | 6 | 16 | 0.5 | 8 | 3.00 | 78.8 / 85 | 8.9 / 10 | 1.1e-15 / 8.9e-16 |
| burgers | 1 | 16 | 2 | 2 | 4.00 | 55.5 / 56 | 16.4 / 17 | 1.1e-16 / 1.1e-16 |
| burgers | 2 | 16 | 2 | 2 | 4.00 | 111.1 / 115 | 12.0 / 13 | 2.2e-16 / 1.7e-16 |
| burgers | 3 | 16 | 2 | 2 | 4.00 | 149.8 / 153 | 10.6 / 12 | 2.2e-16 / 3.3e-16 |
| burgers | 4 | 16 | 2 | 2 | 4.00 | 179.4 / 190 | 9.6 / 11 | 4.4e-16 / 4.4e-16 |
| burgers | 5 | 16 | 2 | 2 | 4.00 | 210.5 / 231 | 9.0 / 10 | 5.6e-16 / 5.6e-16 |
| burgers | 6 | 16 | 2 | 2 | 4.00 | 236.0 / 276 | 8.5 / 10 | 7.8e-16 / 6.7e-16 |
| burgers | 1 | 16 | 10 | 1 | 4.00 | 103.5 / 105 | 25.8 / 28 | 1.1e-16 / 1.1e-16 |
| burgers | 2 | 16 | 10 | 1 | 4.00 | 200.0 / 212 | 20.0 / 21 | 3.3e-16 / 2.2e-16 |
| burgers | 3 | 16 | 10 | 1 | 4.00 | 268.2 / 280 | 17.8 / 18 | 3.3e-16 / 2.2e-16 |
| burgers | 4 | 16 | 10 | 1 | 4.00 | 333.8 / 348 | 15.5 / 16 | 3.3e-16 / 3.3e-16 |
| burgers | 5 | 16 | 10 | 1 | 4.00 | 401.8 / 407 | 15.2 / 18 | 4.4e-16 / 3.3e-16 |
| burgers | 6 | 16 | 10 | 1 | 4.00 | 471.8 / 492 | 13.0 / 14 | 4.4e-16 / 5.6e-16 |
| advection | 3 | 8 | 0.5 | 16 | 1.00 | 59.6 / 77 | 9.5 / 10 | 4.7e-15 / 4.4e-15 |
| advection | 3 | 32 | 0.5 | 64 | 1.00 | 57.2 / 86 | 10.0 / 10 | 5.2e-15 / 7.2e-12 |
| advection | 3 | 64 | 0.5 | 128 | 1.00 | 51.5 / 83 | 9.0 / 9 | 2.7e-13 / 1.2e-11 |
| advection | 3 | 8 | 10 | 1 | 1.00 | 890.5 / 942 | 17.0 / 17 | 3.0e-15 / 5.1e-15 |
| advection | 3 | 32 | 10 | 4 | 1.00 | 813.9 / 930 | 33.1 / 49 | 1.0e-14 / 9.3e-15 |
| advection | 3 | 64 | 10 | 7 | 1.00 | 871.4 / 1011 | 36.6 / 51 | 1.1e-14 / 1.1e-14 |
| burgers | 3 | 8 | 0.5 | 4 | 3.00 | 54.2 / 55 | 9.9 / 10 | 3.3e-16 / 5.6e-16 |
| burgers | 3 | 32 | 0.5 | 15 | 3.00 | 55.1 / 66 | 9.7 / 10 | 1.0e-15 / 7.8e-16 |
| burgers | 3 | 64 | 0.5 | 29 | 2.00 | 47.4 / 53 | 9.5 / 10 | 1.0e-14 / 1.4e-15 |
| burgers | 3 | 8 | 10 | 1 | 4.00 | 136.2 / 147 | 10.2 / 11 | 2.2e-16 / 2.2e-16 |
| burgers | 3 | 32 | 10 | 1 | 4.00 | 538.0 / 563 | 36.2 / 40 | 4.4e-16 / 3.3e-16 |
| burgers | 3 | 64 | 10 | 2 | 4.00 | 575.8 / 626 | 37.9 / 46 | 4.4e-16 / 5.6e-16 |

Observations:

* Without preconditioning the count grows roughly linearly in the CFL and in N (advection N=6: 104 / 330 / 1653 at CFL 0.5 / 2 / 10) and for Burgers at CFL 10 it
  grows with Ne (136, 268, 538, 576 for N=3, Ne = 8, 16, 32, 64): information has to travel through ~CFL elements per slab, one element per Krylov
  iteration.
* The element-block-Jacobi preconditioner removes the dependence on N and cuts the counts by 2x (N=1, CFL 0.5) to 50x (advection N=6, CFL 10: 1653 -> 31): 8.5-16 iterations for CFL 0.5-2 independent of N and of the mesh (advection,
  Burgers); at CFL 10 it needs 10-38 (advection N=3: 17, 27, 33, 37 for Ne = 8, 16, 32, 64; it still grows with the number of elements a signal crosses in one slab).
  This is consistent with the growth with CFL reported in T1 Rem. 5.3; the preconditioner is a baseline, a block-tridiagonal line solve (lead decision in #6) is the cure for CFL >> 1.
* Newton: 1 step for linear advection (J constant, one sparse/dense factorisation per dt), 3 (CFL 0.5), 4 (CFL 2, 10) for Burgers, independent of N (means below 3 mean that some slabs needed only 2).

## 6. Findings relevant to T1 and L0-D

1. Discretisation as specified works without modification; no discrepancy with T1 (issue #6) found in sign conventions
   (D-, D+, l+-, upwind time lifting), Pade equivalence, and the N+1 / N+2 slab-end order of collocated nonlinearities.
2. Refinement of one point in T1 Prop 2.3 ("d_xi Pi_N P f != Pi_N d_xi P f and the former breaks conservation"): it is the *combination* of a projected
   volume flux with traces of the *unprojected* flux that loses conservation. Projecting first and using the traces of the projected flux in D-+ is conservative
   and algebraically **identical** to the Galerkin form, because the weak form only sees f through int v_xi f = int v_xi Pi_N f
   (`selfcheck.py`: residuals differ by < 1e-12; both conserve mass to 1e-16).
3. CGL-collocated nonlinearities cost one to N time-order (slab-end N+1/N+2 instead of 2N+1) and give a small non-dissipative energy
   drift on coarse meshes at high N; over-integration with M = floor(3N/2)+1 Gauss points fixes this for quadratic flux.
4. A fixed-T accuracy study at CFL 10 is dominated by the single-slab time error; use time-refinement studies (section 4) for slab-end claims.

## 7. Recommendations for the C++ implementation (L0-D)

* Reproduce section 3 values for N=1..6 (advection N=3, Ne=16, CFL 0.5: 2.60e-05; Burgers N=3, Ne=16, CFL 0.5: 3.04e-05; Burgers N=2, Ne=32, CFL 0.5: 3.45e-05) and the
  Pade/series check of section 2 to rounding; conservation to 1e-13.
* Use nodal CGL storage with node 0 = +1 (as here) or document the opposite ordering; faces are `k=0` and `k=N`, time traces `j=N` (tau=-1) and `j=0` (tau=+1).
* Provide the exact (complex-step or hand-coded) Jacobian with 3-colouring of elements for the dense/sparse path and element-block extraction; implement the
  quadrature-free exact-product + Pi_N path for polynomial flux (needed for 2N+1) with M >= (3N+1)/2 Gauss points.
* Newton with constant-in-time initial guess converged in <= 5 steps (with the backtracking safeguard) on smooth data; shock formation within a slab was not tested here (T1 reports plain-Newton divergence there).
* Block-Jacobi is cheap and removes the N-dependence, but plan for a line (block-tridiagonal) solve for CFL > ~2.
* GMRES counts above are for restart 60; a small `maxl` (as in KINSOL SPGMR) will stagnate earlier for unpreconditioned runs.

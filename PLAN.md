# Space-time Chebyshev DG for the Baer–Nunziato equations — Project Plan

Status: Phase 1 in progress. Owner of this document: lead (integration/architecture).

## 0. Fixed design decisions (v1)

| Item | Decision | Rationale |
|---|---|---|
| Dimension | 1D, tensor-product-ready data layout | Verify the method before paying for multi-D |
| Basis | Chebyshev $T_n$ on CGL nodes $\xi_k=\cos(\pi k/N)$, compile-time degree `N` | Exact coefficient algebra, DCT transforms |
| Weak form | Unweighted $L^2$ Galerkin, strong form, Legendre-test lifting | Keeps local conservation; no mass matrix |
| Nonlinear terms | Collocation at CGL nodes + DCT (Atkins–Shu quadrature-free) | Fluxes are rational in $q$ |
| Time coupling | ADER-type local space-time predictor (Picard) + explicit path-conservative corrector | Element-local, matrix-free; JFNK implicit slabs = v2 |
| Non-conservative products | Path-conservative (DLM), linear segment path, Rusanov fluctuations first, Osher-type (Dumbser–Toro 2011) later | |
| Model | 7-eq. BN, phase 1 = "solid", phase 2 = "gas", $u_I=u_1$, $p_I=p_2$, stiffened gas per phase | Standard closure; NCPs live on LD $u_I$-field |
| Relaxation | Finite-rate source terms, default off ($\mu=\lambda=0$) | Added after hyperbolic part is verified |
| Shock capturing | a posteriori subcell FV fallback (MOOD-type) | No SBP structure available with Chebyshev |
| Language/build | C++23 (GCC 13 / Clang 18), CMake ≥ 3.25, std library only, own test harness | |

## 1. Notation and conventions (binding for all components)

State vector (conservative), `stdg::bn::State = std::array<double,7>`:

| idx | name | quantity |
|---|---|---|
| 0 | `a1`   | $\alpha_1$ ($\alpha_2 = 1-\alpha_1$) |
| 1 | `ar1`  | $\alpha_1\rho_1$ |
| 2 | `aru1` | $\alpha_1\rho_1u_1$ |
| 3 | `are1` | $\alpha_1\rho_1E_1$ |
| 4 | `ar2`  | $\alpha_2\rho_2$ |
| 5 | `aru2` | $\alpha_2\rho_2u_2$ |
| 6 | `are2` | $\alpha_2\rho_2E_2$ |

System: $\partial_t q + \partial_x f(q) + B(q)\partial_x q = S(q)$ with

- $f = (0,\ \alpha_1\rho_1u_1,\ \alpha_1(\rho_1u_1^2+p_1),\ \alpha_1u_1(\rho_1E_1+p_1),\ \text{same for phase 2})$
- $B(q)\,\delta q$ depends only on $\delta\alpha_1$: $(u_I,\ 0,\ -p_I,\ -p_Iu_I,\ 0,\ +p_I,\ +p_Iu_I)\,\delta\alpha_1$
- Stiffened gas: $p = (\gamma-1)\rho e - \gamma\pi$, $c^2 = \gamma(p+\pi)/\rho$.
- Relaxation: $S_{a1} = \mu(p_1-p_2)$; momentum $\pm\lambda(u_2-u_1)$; energy $\pm\lambda u_I(u_2-u_1) - \mu p_I(p_1-p_2)$ (signs: phase 1 gets $+$ drag, $-\,p_I\,\mu(p_1-p_2)$ work).

Reference element: $x = x_i + \tfrac{\Delta x}{2}\xi$, $t = t^n + \tfrac{\Delta t}{2}(1+\tau)$, $\xi,\tau\in[-1,1]$.

Space-time coefficient layout: `c[j*(N+1) + i]` multiplies $T_i(\xi)T_j(\tau)$ (space index fastest). Each coefficient is a `State`.

### 1.1 Strong-form semi-discrete DG with fluctuations

Fluctuations at an interface with left/right traces $q_L,q_R$ satisfy
$D^-(q_L,q_R) + D^+(q_L,q_R) = \int_0^1 A(\psi(s))\,\psi'(s)\,ds$, $\;D^\pm(q,q)=0$,
with $A = \partial f/\partial q + B$ and $\psi(s)=q_L+s(q_R-q_L)$. For conservative systems $D^- = G - f(q_L)$, $D^+ = f(q_R) - G$.
Path-conservative Rusanov: $D^\pm = \tfrac12\big[f(q_R)-f(q_L) + \tilde B\,\Delta q\big] \pm \tfrac12 s_{\max}\Delta q$, $\tilde B\Delta q = \int_0^1 B(\psi)\,ds\,\Delta q$.

Element update ($\ell^\pm$ = Chebyshev coefficients of the degree-$N$ $L^2(-1,1)$ Riesz representer of evaluation at $\xi=\pm1$, i.e. $\sum_j \tfrac{2j+1}{2}(\pm1)^jP_j$):
$$
\partial_t\hat q_i = -\frac{2}{\Delta x}\Big[\widehat{\partial_\xi \mathcal I_N f} + \widehat{\mathcal I_N(B\,\partial_\xi q_h)} + \ell^{+}D^-_{i+1/2} + \ell^{-}D^+_{i-1/2}\Big] + \widehat{\mathcal I_N S}.
$$

### 1.2 ADER predictor (element-local)

Find $p_h\in Q_N$ on $\hat K$ with, for each $\xi$-mode, $\partial_\tau p + \ell^-_\tau\,(p(\cdot,-1) - q_h^n) = \tfrac{\Delta t}{2}\,\Pi_N R(p)$,
$R(p) = -\tfrac{2}{\Delta x}(\partial_\xi\mathcal I_N f + \mathcal I_N(B\partial_\xi p)) + \mathcal I_N S$, solved by Picard iteration using the precomputed inverse of the $(N+1)^2$ temporal operator $L_\tau = \partial_\tau + \ell^-_\tau\,\mathrm{ev}_{-1}$.

### 1.3 Corrector

$\hat q_i^{n+1} = \hat q_i^n + \tfrac{\Delta t}{2}\int_{-1}^{1}\big[\text{RHS of 1.1 evaluated on } p_h(\cdot,\tau)\big]d\tau$, with face fluctuations evaluated at CGL time nodes, DCT'd in $\tau$, integrated exactly.

## 2. Work breakdown and ownership

Subagents edit **only** the files they own; the lead owns `CMakeLists.txt`, `include/stdg/core.hpp`, `tests/test_util.hpp`, this plan, and all git commits.

| Phase | Work package | Owner | Files | Depends on |
|---|---|---|---|---|
| 1 | WP-A Chebyshev coefficient algebra | agent A | `include/stdg/cheb/*`, `tests/cheb/*` | — |
| 1 | WP-B BN physics (EOS, flux, NCP, waves, relaxation) | agent B | `include/stdg/bn/*`, `tests/bn/*` | — |
| 2 | WP-C Fluctuations + 1st-order path-conservative FV reference solver | agent C | `include/stdg/bn/fluctuations.hpp`, `include/stdg/fv/*`, `tests/fv/*`, `apps/fv_*` | B |
| 2 | WP-D DG element operator, ADER predictor, corrector | agent D | `include/stdg/dg/*`, `include/stdg/time/*`, `tests/dg/*` | A, B (C's fluctuation interface) |
| 3 | WP-E a posteriori subcell limiter, Riemann problem driver | agent E | `include/stdg/limit/*`, `apps/riemann*` | C, D |
| 3 | WP-F Verification: MMS convergence, Riemann benchmarks vs FV reference | agent F | `tests/verification/*`, `docs/verification.md` | D, E |
| 4 | WP-R Independent code/maths review (not anchored on author's reasoning) | agent R | report only | all |

Acceptance gates (lead checks before commit): clean build with `-Wall -Wextra -Wpedantic -Werror` on GCC and Clang, all CTest tests pass, documented convergence orders.

## 3. Deferred (v2)

Implicit space-time slabs (JFNK, block-Jacobi preconditioning), stiff/instantaneous relaxation, Osher-type fluctuations, multi-D tensor elements, dealiasing by padding.

# Space-time Chebyshev DG system code for area-averaged n-phase Baer–Nunziato flow

Status: **L0 in progress.** This document is owned by the lead and is binding for all subagents.

## 1. Agreed decisions

| # | Topic | Decision |
|---|---|---|
| D1 | Model | Area-averaged (quasi-1D along a centerline) **n-phase Baer–Nunziato**: phase 1 = liquid water, phase 2 = steam, phases 3..n = non-condensable gases, **each a separate BN phase** ($\alpha_k,\rho_k,u_k,p_k,E_k$). |
| D2 | Time coupling | **Implicit space-time DG slabs** for fast and slow transients; nonlinear backend **SUNDIALS KINSOL** (Jacobian-free Newton–Krylov, SPGMR/SPFGMR, element-block preconditioner via `KINSetPreconditioner`; Anderson fixed point as fallback). Low-Mach-corrected fluctuations. |
| D3 | Basis | Chebyshev $T_n$ in space and time, CGL nodes, Legendre-test lifting (mass-matrix-free strong form), nonlinear terms by CGL collocation + DCT. Dealiasing by padding: benchmark item. |
| D4 | Water/steam EOS | **IAPWS-IF97 represented by Chebyshev surrogates**, phase-wise, extended into metastable states. Two candidates behind one interface, decided by benchmark: (A) $s(\rho,e)$; (B) $f(\rho,T)$ with inner Newton for $T$. All Jacobian entries from exact coefficient derivatives. NCG: ideal gas (per-species $c_v$ fits). |
| D5 | Interphase exchange | Entropy-consistent **finite-rate relaxation** (pressure, velocity, temperature, Gibbs) for all phase pairs; rate coefficients from a pluggable closure (constants for verification, correlations for applications); gas–gas pairs near-instantaneous; no NCG–water mass transfer. Non-condensable degradation of condensation via the rate closure. |
| D6 | Vanishing phases | Residual $\alpha_{\min}$ + $\alpha$-scaled relaxation (trace phase slaved); positivity-preserving entropy-satisfying low-order path-conservative scheme as subcell fallback and preconditioner basis; positivity in Newton by KINSOL constraints or variable transform (benchmark). Complementarity/semismooth formulation: later research branch. |
| D7 | Geometry | Pipes defined by **3D point sets → Chebyshev centerline curves**; arc length, tangent (gravity), curvature from exact derivatives; $A(s)$, $D_h(s)$ per pipe. **Networks** of pipes with junctions/0D volumes from the start of L6. |
| D8 | Heat structures | **1D axisymmetric radial conduction** per centerline station; $r_i=0$ solid cylinder (rod), $r_i>0$ pipe wall; fluid inside pipe, around rod, or in annulus (all three). Chebyshev in $r$ with parity regularity at $r=0$; same space-time slabs; monolithic KINSOL coupling. No axial wall conduction in v1. |
| D9 | Reactor kinetics | **Chebyshev-native point kinetics** in the same slabs and residual: 6 delayed groups; decay heat from **public nuclear data** (summation over evaluated decay/yield libraries, fitted to exponential groups, provenance recorded) with user-supplied ANS-5.1 files optional and a DCD-matching option; I/Xe and Pm/Sm poisoning; feedback (Doppler, moderator density/temperature, boron) with exact Jacobians. |
| D10 | Target | Reproduce **APR1400 DCD** analyses, layer by layer (§3). DCD comparison is code-to-code; internal verification and separate-effect validation gates remain mandatory. Redacted DCD inputs documented as assumptions. |
| D11 | Parallelism | **Serial v1**, contiguous element-blocked layout. |
| D14 | Licence | MIT for the repository; bundled data must be public and MIT-compatible with recorded provenance. |
| D15 | Representation | **Chebyshev throughout.** Every stored or exchanged polynomial (DG unknowns, traces, geometry, EOS surrogates, conduction, kinetics) is a Chebyshev series; nonlinear terms are evaluated only at (padded) CGL nodes and returned via DCT-I + Π_N. Other bases (Legendre test space, Bernstein bounds, conversions) exist only as internal operators of `stdg::cheb`, never as data. Enforced by `tools/ci/check_chebyshev_only.py` in CI, the PR checklist and every reviewer brief. |
| D16 | Solver tolerances | **KINSOL defaults only.** Nonlinear stopping uses KINSOL's default tolerances (fnormtol = uround^(1/3), scsteptol = uround^(2/3)) with the residual and unknown scaling defined by the discretization; no hand-picked tolerance gates in library defaults. Conditioning and positivity indicators are *reported*, not used to reject, unless the quantity is exactly invalid (zero/non-finite pivot, non-finite residual or P⁻¹v, inadmissible state). Tests may assert convergence orders and round-off identities, not tuned solver thresholds. |
| D17 | Solver scaling | **SI everywhere, scaling only at the solver boundary.** SI units for I/O, data, EOS, kernels and solver unknowns; no dimensionless unknowns are stored and the pressure is not split. Scaling is two diagonal vectors applied at the solver boundary and recomputed for every slab from that slab: `u_scale = 1/U`, with U the magnitude of each unknown from the slab-start state (phase k: Aα_kρ_k·(1, c_k, c_k²) for mass, momentum, energy; other unknowns: their own magnitude); `f_scale = 1/S`, S = max(B, 100·γ_n·T/u^(1/3)) per component and field, with B the residual of the canonical predictor, T = \|J\|·U, γ_n = n·u/(1−n·u) the round-off bound of one residual entry with n the kernel's declared operation count, u the unit round-off, and 100 = 1/0.01 KINSOL's initial-guess factor. KINSOL tolerances stay at their defaults (D16). No reference Mach number, velocity, pressure or length. The preconditioner equilibrates internally with (T, U); the PTC mass matrix is diag(T/U). Documented limit: the dynamic pressure is certified down to M ≈ 1e-4. Assessment: #76; ADR 0017. |
| D19 | Admissibility | **Hard conditions are exact; everything else is reported.** A state is inadmissible iff $A\le0$, some $\alpha_k\le0$ or $A\alpha_k\rho_k\le0$, a value is not finite, an EOS returns `invalid`, or $c_k^2\le0$. No condition on the sign of $p$ or $e$: negative pressure is admissible where the EOS is valid. Status: `in_table` admissible; `extended` admissible, counted and reported; `invalid` inadmissible (`CallbackStatus::inadmissible`). The boundary of an IF97 phase domain is the edge of the declared table set; it is not convex in $(\rho,\rho e)$ (liquid: concave) and is not convexified, so the energy side is checked pointwise by the status and element-wide certificates cover $\rho$, $\alpha$ and EOS with affine $\phi_k$ (ideal, stiffened gas). $\alpha_{\min}$ is a declared model input with default $u^{1/3}\approx6.06\times10^{-6}$ (resolution floor of $\alpha_1=1-\sum\alpha_l$ under D16/D17); results state it and phase-appearance cases report the sensitivity to it. ADR 0019. |
| D24 | KINSOL outcome, recovery, steady state | **Converged means KINSOL's own residual test at the returned iterate.** A solve is converged iff ‖f_scale·F(u)‖∞ ≤ fnormtol holds at the returned iterate and the flag is non-negative. `KIN_SUCCESS` and `KIN_INITIAL_GUESS_OK` qualify as returned; for `KIN_STEP_LT_STPTOL` the wrapper evaluates F once at the returned iterate and applies the test (pass: converged; fail: `step_tolerance` after a full Newton step, else `stalled`, both not converged). The step test never certifies convergence; no tolerance is added (D16). Initial-guess returns are counted only for KINSOL's 0.01·fnormtol test. A tolerance decides acceptance (KINSOL defaults only); a path parameter (Krylov sizes, iteration limits, PTC parameters, retry counts) cannot change what is accepted and is allowed if listed, reported when used and not asserted in tests. `march()` retries a failed slab with the PTC fallback by default (same equations, same test); subdividing the slab (factor 2, at most 5 levels) is opt-in. PTC keeps its current form; one Newton iteration per pseudo step is measured in WP-SS. Eisenstat–Walker choice 1 stays. A steady state is certified when a solve of the steady residual, D17-scaled at the state itself, returns `KIN_INITIAL_GUESS_OK`; a slab accepted at the initial guess is not a certificate, because it depends on the slab length. `STDG_SUNDIALS_LOGGING_LEVEL` (default 2) is added. Order gates stay two-sided; LM-1 on the first-order slab uses the exact compressible reference and one more refinement level. ADR 0024; PRs #99, #110; issue #101. |
| D12 | Language/build | C++23 (GCC 13, Clang 18), CMake ≥ 3.25; SUNDIALS (latest release, pinned at first build) is the only third-party dependency; own minimal test harness + CTest. |
| D13 | Process | **Autonomous team on GitHub.** Subagents work in separate git worktrees, one branch + issue + PR per work package; lead reviews, tests, merges into `claude/serene-cray-nyaihk`; independent review agent per layer; lead approves layer gates via a gate issue. All notes, design discussion and decisions are recorded on GitHub (issues, PR descriptions/reviews, `docs/`), which is where the user follows progress and may intervene. |
| D18 | Break flow | **Two explicit break elements; no flux cap on a Riemann flow and no prescribed-flux equality.** (i) *Open end*: half-Riemann boundary, choking from the resolved equations (best estimate for a full-area pipe break). (ii) *Critical-flow junction*: a component between a volume node and a reservoir with one unknown mass flux $g$ and the row $\operatorname{mid}\big(g+C_DG_c(Y_R),\ \hat v g\lvert g\rvert/(2C_D^2)-(p_J-p_R),\ g-C_DG_c(Y_J)\big)=0$; $G_c(p_0,h_0)$ (Moody, Henry–Fauske or the model of the reproduced code) is a continuous Chebyshev series evaluated at the node (stagnation) state, $C_D$ is an input of the case. Used for breaks smaller than the pipe, relief valves, tube ruptures and licensing reproduction; a pipe-end break that must reproduce a correlation flow is pipe end → volume node → junction, and its flow is bounded by what the pipe delivers. ADR 0018. |

## 2. Governing equations (reference form)

For $k=1..n$, with $A(s)$ the flow area along arc length $s$ and $\sum_k\alpha_k=1$:

$$
\begin{aligned}
&\partial_t\alpha_k + u_I\partial_s\alpha_k = \mathcal R^{\alpha}_k,\\
&\partial_t(A\alpha_k\rho_k) + \partial_s(A\alpha_k\rho_ku_k) = A\,\Gamma_k,\\
&\partial_t(A\alpha_k\rho_ku_k) + \partial_s\big(A\alpha_k(\rho_ku_k^2+p_k)\big) - A\textstyle\sum_l P_{kl}\partial_s\alpha_l - \alpha_kp_k\partial_sA = A(\mathcal M_k + \alpha_k\rho_k\,\mathbf g\cdot\mathbf t + \tau^{w}_k),\\
&\partial_t(A\alpha_k\rho_kE_k) + \partial_s\big(A\alpha_ku_k(\rho_kE_k+p_k)\big) - A\textstyle\sum_l P_{kl}V_{kl}\partial_s\alpha_l = A(\mathcal E_k + \alpha_k\rho_ku_k\,\mathbf g\cdot\mathbf t + q^{w}_k),\\
&\partial_tA = 0.
\end{aligned}
$$

N-phase interface closures $P_{kl},V_{kl}$ (Hérard 2007; Müller–Hantke–Richter 2016): candidates benchmarked in L4 against the entropy inequality.

Discrete form: strong-form path-conservative DG on space-time elements, fluctuations $D^\pm$ with $D^-+D^+=\int_0^1A(\psi)\psi'ds$, element update
$-\tfrac{2}{\Delta s}[\widehat{\partial_\xi\mathcal I_Nf}+\widehat{\mathcal I_N(B\partial_\xi q)}+\ell^+D^-+\ell^-D^+]$, upwind time-face lifting, all slabs/heat structures/kinetics assembled into one KINSOL residual.

## 3. Layered roadmap

| Layer | Content | Gate | Parallel with |
|---|---|---|---|
| L0 | Chebyshev algebra (1D/2D/3D tensor), centerline curves from 3D points, SUNDIALS/KINSOL build + `N_Vector` wrapper, implicit space-time DG for Burgers | Spectral accuracy; order $N+1$; JFNK convergence with block preconditioner | — |
| L1 | Single-phase quasi-1D Euler on curved pipe: $A(s)$, gravity, path-conservative $\partial_sA$, low-Mach fluctuations, positivity-preserving FV fallback | MMS; well-balanced nozzle; shock tube; Mach $10^{-3}$ | L2, L2b |
| L2 | IF97 Chebyshev surrogates (A) $s(\rho,e)$ and (B) $f(\rho,T)$, liquid/vapour incl. metastable | Error vs reference IF97; consistency; benchmark → choose | L1, L2b |
| L2b | Point kinetics + decay heat + poisoning (prescribed reactivity) | Analytic/reference PKE solutions (step/ramp reactivity), ANS-5.1 tables, Xe transients; order $2N+1$ at slab ends | L1, L2 |
| L3 | Two-phase water/steam BN with full relaxation, residual $\alpha$, positivity | BN Riemann problems; Edwards–O'Brien blowdown | L5a |
| L4 | n-phase BN with NCG phases (sole production model), closure C1 with the trace-liquid singularity fix (T2 #7), gas–gas p/u/T relaxation, mixing entropy, Dalton force | Entropy production; 3-phase Riemann; N₂ slug into steam at $\alpha_1\to\alpha_{\min}$; agreement with the reduced liquid + gas-mixture model in the relaxed limit (verification reference only) | L5b |
| L5a | Radial heat structures (rod/pipe/annulus), wall coupling, kinetics feedback hookup | Analytic conduction; heated pipe; coupled kinetics–rod test | L3 |
| L5b | Wall friction/heat transfer: single-phase → boiling, CHF, post-CHF | Correlation reproduction; heated channel | L4 |
| L6 | Networks: junctions, 0D volumes, BCs, valves, breaks/critical flow | Junction conservation; natural-circulation loop; break blowdown | — |
| L7 | Pumps (homologous), pressurizer, two-sided SG, SITs with N₂, trips/control | Component tests | partly |
| L8 | APR1400 DCD: Ch.15 non-LOCA (15.1–15.3) → SGTR (15.6.3) → SBLOCA → LBLOCA (15.6.5) → Ch.6 containment | Trends/timings vs DCD with documented discrepancies | — |

Every layer: unit tests, verification report (`docs/gates/Lx.md`), independent review agent, gate issue closed by the lead.

## 3b. Mathematics track (`docs/theory/`)

The theory manual is written ahead of / alongside the layer that implements it and is the reference the code is reviewed against. Each chapter: assumptions, governing equations, discrete formulation, propositions with proofs (or clearly labelled proof sketches/conjectures), implementation consequences (exact formulas, Jacobian structure, test cases), and verified references. Derivations are checked by scripts in `docs/theory/checks/` (Python + SymPy/NumPy, not part of the C++ build). Every chapter gets an adversarial mathematical review before merge.

| Chapter | Content | Needed by |
|---|---|---|
| T1 | Space-time Chebyshev DG for path-conservative systems: strong form, Legendre-test lifting, time upwinding (Padé equivalence), conservation, collocation/aliasing, slab residual and Jacobian structure, block-Jacobi preconditioning | L0-D, L1 |
| T2 | Area-averaged n-phase BN model: closures $P_{kl},V_{kl}$, entropy inequality, eigenstructure/hyperbolicity/resonance, entropy-consistent relaxation, $\partial_sA$ term and well-balancing, vanishing-phase regularization | L1, L3, L4 |
| T3 | Chebyshev IF97 surrogates: thermodynamic consistency, stability (concavity) conditions, metastable extension, derivative error propagation, Jacobians for (A) $s(\rho,e)$ and (B) $f(\rho,T)$ | L2 |
| T4 | Point kinetics, ANS-5.1 decay heat, I/Xe and Pm/Sm in time-DG: stability, positivity, accuracy, feedback Jacobians | L2b |
| T5 | Radial conduction in Chebyshev DG: $r$-weighted forms, regularity at $r=0$, wall coupling, conjugate interface conditions | L5a |
| T6 | Junctions and critical flow for n-phase BN (path-conservative junction Riemann problem, choking) | L6 |

## 4. Open benchmark items (decided by data, not upfront)

EOS surrogate (A) vs (B); dealiasing (none vs padded); positivity (constraints vs transform); N-phase closures; preconditioner variants; polynomial degree range (expected $N=2$–$6$).

## 5. Deferred

MPI/GPU, axial wall conduction, complementarity formulation for phase disappearance, multi-D components.

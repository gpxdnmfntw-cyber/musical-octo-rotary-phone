# n-phase Baer–Nunziato kernels (WP-BN)

WP-BN, issue #80. Header-only kernels in `include/stdg/bn/` (namespace `stdg::bn`) for the area-averaged n-phase Baer–Nunziato model of T2: water, steam and n−2 non-condensable gases, each a separate phase. The kernels are pointwise physics plus the per-element pipeline; the slab driver is `SystemSlab` (L1-B, PR #67; this branch contains #67's head and `test_bn_system_slab` runs `bn::law` in it). Boundary conditions, wall friction and heat transfer, junctions and closure correlations are later work packages.

Theory reference: `docs/theory/T2-nphase-bn.md` (model, closure C1, Dalton forces, trace-liquid lock, relaxation, §9 implementation) and `docs/theory/T1-spacetime-dg.md` (path-conservative DG). Statements below cite T2 by proposition number.

## Equations

Unknowns (T2 §9.1, zero-based phase index in the code: 0 liquid, 1 steam, 2… non-condensables):

$$
q=(\alpha_1,\dots,\alpha_{n-1}\;|\;U_0\;|\;\dots\;|\;U_{n-1}),\qquad U_k=A\alpha_k\rho_k\,(1,\;u_k,\;E_k),\qquad \alpha_0=1-\sum_{l\ge1}\alpha_l ,
$$

so $m=4n-1$ dynamic unknowns. Area $A(s)$ and potential $\varphi(s)=-\mathbf g\cdot\mathbf x(s)$ are stationary fields (`n_aux = 2`), as in `stdg::euler`. `index_alpha(l) = l-1`, `index_u(n,k,j) = (n-1)+3k+j`.

$$
\partial_tq+\partial_sf(q;A)+B(q;A,\varphi)\,\partial_s(q,A,\varphi)=S(q;A).
$$

- Flux of phase $k$: $A\alpha_k(\rho_ku_k,\ \rho_ku_k^2+p_k,\ u_k(\rho_kE_k+p_k))$; the $\alpha$ rows have no flux.
- Closure C1 (T2 Cor. 2.4): $u_I=u_0$ (liquid velocity). Each gas feels its own pressure: $M_k=p_k\partial_s\alpha_k$ for gases, $M_0=-\sum_{l\ge1}p_l\partial_s\alpha_l$. Rows: $\alpha_l$: $u_0\partial_s\alpha_l$; momentum: $-AM_k$; energy: $-u_0AM_k$.
- Wall term $-\alpha_kp_k\partial_sA$ (T2 Prop. 1.2) and gravity as a non-conservative product in $\varphi$ (momentum $+A\alpha_k\rho_k\partial_s\varphi$, energy $+A\alpha_k\rho_ku_k\partial_s\varphi$), exactly as in `stdg::euler`.
- Pairwise gas–gas Dalton forces (T2 Prop. 3.6, decision M5), oriented form $b=1$: for gases $j<i$, $f_{ji}=-\alpha_ip_i(\partial_sx_j-x_j\partial_sx_i/x_i)$ with mole fractions $x_k=m_kR_k/N$, force $+f_{ji}$ on $j$ and $-f_{ji}$ on $i$, work at $u_j$. No liquid reaction. Switch: `model_options::dalton` (default on; no effect for $n\le2$).

For $n=1$ the model is `stdg::euler`, and the kernels reproduce it (test `test_bn_single_phase`: pointwise kernels bitwise equal, fluctuations, Jacobians and element pipeline equal to rounding, measured difference 0).

## Phase EOS (`eos.hpp`)

`PhaseEos` = `stdg::euler::Eos` (pressure with partials to second order, status, inverse $e(\rho,p)$) plus `caloric(rho, e)` returning $T$, $T_\rho$, $T_e$, $s$ and a status. The EOS must be thermodynamically consistent ($s_e=1/T$, $s_\rho=-p/(\rho^2T)$); the kernels differentiate $s$ through these identities. `GasEos` adds `gas_constant()`. Phases 1… must be `GasEos`; this is checked at compile time.

| EOS | Use | Data |
|---|---|---|
| `stiffened_gas{gamma, p_inf, cv, q, s_ref}` | verification liquid and steam | form of Le Métayer–Massoni–Saurel as cited in T2 [LMS04] (paper not re-read); the test parameters are those of `docs/theory/checks/t2_model.py`, which T2 calls illustrative |
| `ideal_gas(R, gamma)` | non-condensables | — |
| `nitrogen()` | N₂ | $R=R_u/W$, $R_u=8.31446261815324$ J/(mol K) (exact SI value $kN_A$; NIST CODATA page checked), $W=2\times14.007$ g/mol (IUPAC abridged standard atomic weight 14.007(1), CIAAW table checked); $\gamma=7/5$ is the rigid-rotor value, derived, not fitted; a verification EOS (D4, D27 ruling 3) |
| `surrogate_phase` (`surrogate_adapter.hpp`) | water or steam from the candidate-(A) surrogate $s(\rho,e)$ | adapter only; steam gas constant `gas_constant_water = 461.526` J/(kg K) (IAPWS-IF97 value, quoted from the IF97 implementation in this repository) |

One EOS evaluation per phase and point (`to_primitive`); everything else ($c^2$, $\kappa=\partial(\rho e)/\partial\rho|_p$, $\varepsilon=\partial(\rho e)/\partial p|_\rho$, $h$, $g$) is exact algebra.

## Admissibility and status

`to_primitive` returns a `state` with `status` = worst of all phases (`in_table`, `extended`, `invalid`). Invalid: $A\le0$, non-finite data, any $\alpha_k\le0$, any phase mass $\le0$, EOS invalid ($c^2\le0$, $T\le0$ included). **There is no condition on the sign of $p_k$** (D19, ADR 0019 §1; D27 ruling 4): a negative pressure is admissible wherever the EOS is valid. For the stiffened gas the EOS status rejects exactly $p+p_\infty\le0$. `test_bn_fluctuation` (`stiffened_liquid_at_negative_pressure_is_admissible`) runs the path identity and the path quadrature with the liquid at $-20\dots-1$ MPa ($n=1,2,3$), at the same accuracy as at positive pressure, and checks that $p=-0.5\times10^9$ Pa is admissible and $p+p_\infty<0$ is not. `stdg::euler` still rejects $p\le0$ until the D19 change lands there (ADR 0019, Consequences), so the $n=1$ equality with `stdg::euler` (`test_bn_single_phase`) is tested at $p>0$ only.

Kernels never throw on an invalid state: fluctuations return zero with `status == invalid`, the element pipeline returns the status. The law exposes `status(q, a)`, `admissible(q, a)` (defined as `status != invalid`, ADR 0062), `face_status(ql, qr, al, ar)` and the templated kernels `flux_t`, `nonconservative_t`, `source_t`, `fluctuations_t` that carry the status. The `SystemLaw` members `fluctuations` and `fluctuation_jacobian` set `FluctuationPair::valid` / `FluctuationJacobian::valid` to "status of both face states is not `invalid`", so `SystemSlab` turns an inadmissible face into a recoverable residual failure. `status(q, a)` with the shared status type `stdg::eos_status` (ADR 0019 §2, `core.hpp`) is part of the concept since WP-L3 (ADR 0027 §7, ADR 0062); `face_status` is not. For the subcell fallback the law declares `n_positive = 2n` linear positive functionals (`positive_functional(i)`: $\alpha_0=1-\sum\alpha_l$, $\alpha_1\dots\alpha_{n-1}$, the phase masses $A\alpha_k\rho_k$), certified per element by the PAD loop (D25), and `n_dmp = 2n` fields of the reported DMP (`dmp(j)`: each $\alpha_k$ and each $\rho_k=A\alpha_k\rho_k/(A\alpha_k)$, ADR 0057).

`monitors(w)` (`monitor.hpp`) reports, without rejecting (D16): smallest $\alpha$, distance to the interface resonance and sonic point (T2 R1, R2), gas–gas slip relative to $c_{g,\min}$ (hyperbolicity with Dalton forces needs slip below about $2c_{g,\min}$, T2 Prop. 3.7), gas–gas pressure imbalance. `monitors(w, relax)` adds the declared $\alpha_{\min}$, the number of phases with $\alpha_k<\alpha_{\min}$ (a D19 indicator) and whether the lock is switched off by the input option.

## Face fluctuations (`fluctuation.hpp`)

$D^\mp=\tfrac12(f_R-f_L+N)\mp\tfrac12d$, so $D^-+D^+=f_R-f_L+N$ exactly (T1 C6).

**Path** (T1 C7, T2 §9.9, issue #29): linear in the primitive variables $w=(\alpha_l,\rho_k,u_k,p_k;A,\varphi)$. The C1, wall and gravity integrands are products of at most five linear functions and contain no EOS evaluation. They are integrated exactly on the CGL nodes of $[0,1]$: 3 nodes (Simpson) up to degree 3, 5 nodes (Clenshaw–Curtis, weights $1,8,12,8,1$ over 30) up to degree 5. Measured against composite Simpson quadrature of the pointwise product (without Dalton forces): $\le4.0\times10^{-16}$ of the flux magnitude.

**Dalton face term** (T2 §3.5): the gas composition is taken linear in the mole fractions; the integrand is a polynomial divided by the linear $x_i$ and is integrated in closed form by `log_path_integral`: orient the path from the end with the larger $x_i$, so $x_i=x_{\max}(1-\epsilon t)$ with $0\le\epsilon<1$, and use the moments $J_k=\int_0^1t^k/(1-\epsilon t)\,dt$. For $\epsilon\le\epsilon_c=u^{1/32}$ ($u$ the unit round-off) $J_k$ is a 32-term series of positive terms (truncation error $u$); otherwise $J_0=\ln(x_{\max}/x_{\min})/\epsilon$ and the recurrence $J_k=(J_{k-1}-1/k)/\epsilon$, whose amplification is bounded by $\epsilon_c^{-K}$ (281 for $K=5$). The logarithm is taken of the ratio of the end values: the earlier form $-\ln(1-\epsilon)/\epsilon$ formed $1-\epsilon$ by subtraction and lost the digits of $x_{\min}/x_{\max}$ (review of #121: relative error $3.6\times10^{-10}$ at a ratio $10^8$, $4\times10^{-6}$ at $10^{12}$, $2\times10^{-2}$ at $10^{16}$). Measured against a long-double reference (Simpson in $y=\ln x$ with $2^{19}$ intervals and one Richardson step): relative error $\le2.8\times10^{-15}$ of $\int|P|$ for $x_R/x_L=1+10^{-6},\,1.0001,\,2,\,10,\,10^4,\,10^6,\,10^8,\,10^{12},\,10^{16}$ and $10^{-4},10^{-8},10^{-16}$ (bound of the recurrence: $3.7\times10^{-13}$), dual derivatives in $(x_L,x_R)$ against complex-step derivatives $\le7.6\times10^{-15}$. Trace-gas fronts at $\alpha_{\min}$ reach ratios $10^6$–$10^8$. Note that the composition path is linear in $x$ while $\alpha_i,p_i,u_j$ follow the primitive path (D27 ruling 2).

**Dissipation** (T2 Prop. 9.5 with $\Phi(0)=0$): phase-wise Roe-type upwinding with the analytic C1 spectrum (T2 Prop. 5.2) at the path midpoint. Each phase uses the `stdg::euler` dissipation with the *balanced pressure jump*

$$
\Delta p_k^\star=\Delta p_k+\frac{\Delta\varphi\int A\alpha_k\rho_k\,d\sigma+c_k}{\int A\alpha_k\,d\sigma},\qquad c_0=\sum_{l\ge1}\Delta\alpha_l\int A(p_l-p_0)\,d\sigma,\quad c_{k\ge1}=0 ,
$$

which is the central momentum part of the phase at $u=0$ divided by $\int A\alpha_k$. The $\alpha$ rows are upwinded with $|\bar u_0|$; the liquid pressure additionally receives the contact part $-|\bar u_0|c_0/\int A\alpha_0$. The result is mapped to conservative variables with $\partial q/\partial w$ at the midpoint. $A$ and $\varphi$ are never diffused. Kinds `roe`, `roe_lm` (low-Mach scaling of the velocity-jump part, as in `stdg::euler`) and `rusanov` reuse `euler::fluctuation_options`. Not included: the change of the gas acoustic speeds by the Dalton forces (T2 Remark 5.8) and the coupling of gas slip and $\Delta A$ into other phases' characteristic fields (rulings 1 and 7). This dissipation is form (a) of D27 ruling 1; for $n\ge3$ it is a **recorded deviation from T2 Remark 5.8(1)**.

**`max_speed` and `rusanov` exclude the Dalton terms.** `max_speed` is $\max_k|u_k|+c_k$ (T2 Prop. 5.2). For $n\ge3$ with Dalton forces the gas acoustic speed is above $c_k$ (729 against 598 m/s in T2 Prop. 3.7), so `max_speed` is then below the spectral radius: the `rusanov` dissipation and every consumer that needs an upper bound of the signal speed (CFL estimates included) are not covered for $n\ge3$ with Dalton forces (D27). Issue #63 gets the spectral bound with Dalton forces.

Properties, all tested (`test_bn_fluctuation`, $n=2,3,4$, values relative to the D17 flux magnitude $A\alpha_k\rho_kc_k\,(1,c_k,c_k^2)$):

| Property | Measured |
|---|---|
| $D^-+D^+=\Delta f+N$, all three kinds | $\le3.3\times10^{-15}$ |
| interface terms conserve total momentum and energy ($\sum_kN_k=0$ without $\Delta A$, $\Delta\varphi$); mass rows exactly 0 | $\le1.1\times10^{-16}$ |
| rest states with jumps of $\alpha$, $\rho_k$, $A$ (uniform gas composition with Dalton forces), Roe kinds (T2 Prop. 9.5(a)) | $\le7.6\times10^{-15}$; Rusanov: 6–19 (not well-balanced, Prop. 9.5(e)) |
| discrete hydrostatic balance with gravity and area jump ($\Delta p_k^\star=0$) | $\le7.5\times10^{-15}$ |
| moving contacts, also with gas–liquid pressure disequilibrium (Prop. 9.5(c),(d)): upwind side $D=0$ | $\le8.0\times10^{-15}$ |
| pure geometry jump at a uniform rest state, all kinds (Prop. 9.5(b)) | $6.4\times10^{-15}$ |
| composition jump at rest with Dalton forces is a force, not a rest state (T2 Remark 5.8(3)) | 0.4–0.6 |

## Sources (`source.hpp`)

T2 Def. 4.1 / §9.5: for every phase pair the processes pressure ($\xi=K^P(p_k-p_l)$), velocity ($f=K^U(u_l-u_k)$), heat ($Q=K^T(T_l-T_k)$) with temperature-weighted interface values $\phi_{kl}=(T_l\phi_k+T_k\phi_l)/(T_k+T_l)$, and water↔steam mass transfer with the affinity of T2 (4.4) including the mixing term $\sigma_1=-R_1\ln x_1$ (saturation at the steam partial pressure, T2 Prop. 3.3). Rate coefficients $K=\kappa\,\alpha_k\alpha_l$ with constant $\kappa$ (verification closure, PLAN.md D5; correlations are L5b). Gas pairs additionally get the Maxwell–Stefan drag $K^U{+}{=}(\sum_G\alpha_kp_k)x_jx_{j'}/\mathcal D_{jj'}$ when a diffusivity is given (physical diffusivity as data, no cap in the default, D27 ruling 6), and, for $n\ge3$, the trace-liquid lock (T2 Def. 2.9):

$$
K^P{+}{=}\frac{\alpha_j\alpha_{j'}\,\omega}{\tau_\star Z},\quad Z=\alpha_{j'}\rho_jc_j^2+\alpha_j\rho_{j'}c_{j'}^2,\qquad K^U{+}{=}\frac{\omega\,m_jm_{j'}}{\tau_\star(m_j+m_{j'})},\qquad \omega=\frac{\alpha_\star}{\bar\alpha}e^{-\bar\alpha/\alpha_\star},
$$

with the smooth floor $\bar\alpha=\alpha_{\min}+\tfrac12\big((\alpha_0-\alpha_{\min})+\sqrt{(\alpha_0-\alpha_{\min})^2+\alpha_{\min}^2}\big)$, positive for every real $\alpha_0$, so $\omega\le2\alpha_\star/\alpha_{\min}$.

Lock inputs (D19; D27 ruling 5), in `relaxation<n>`:

- `alpha_min`: a declared model input with default $u^{1/3}=\sqrt[3]{\epsilon_{\rm mach}}\approx6.06\times10^{-6}$ (D19). $\alpha_{\min}\le0$ is an input error.
- `tau_star`: a declared model input, **one value per case, not per slab**, set by the case setup from (M4) with equality (`trace_liquid_frequency` gives $\omega_{\rm tl}$ of T2 Prop. 2.8(b)). The lock is mandatory for $n\ge3$: `tau_star <= 0` is an input error unless the lock is switched off explicitly with `lock_off = true`; `lock_off` together with `tau_star > 0` is also an error. The option is written to the result (`source_result::lock_off`, `monitor::lock_off`).
- `alpha_star` $=10^{-2}$, T2's default.

Input errors throw `stdg::contract_violation` from every source evaluation (`relaxation::validate`), tested in `test_bn_jacobian`. `relaxation_source` also returns the entropy production (sum of rate × affinity). `entropy`, `entropy_flux`, `entropy_gradient` implement $S=A\sum_km_k(s_k+\sigma_k)$ (T2 §3.2, Lemma 9.1). `trace_liquid_frequency` gives $\omega_{\rm tl}$ of T2 Prop. 2.8(b) for the design rule (M4).

Tested (`test_bn_relaxation`, `test_bn_trace_liquid`):

| Property | Measured |
|---|---|
| conservation of water+steam mass, each non-condensable mass (exactly 0), total momentum, total energy | $\le1.9\times10^{-16}$ |
| production $=\nabla S\cdot S$; $\ge0$ for every process alone and together | $\le3.6\times10^{-16}$ |
| discrete entropy inequality of backward Euler, $S(q^1)-S(q^0)\ge\Delta t\,\dot S(q^1)\ge0$, $\Delta t=10^{-10}\dots6.7\times10^{-3}$ s | minimum $-9.2\times10^{-16}$ (relative to $\sum|A m_ks_k|$) |
| equilibrium: $S=0$ at $g_0=g_1+R_1T\ln x_1$; with $g_0=g_1$ instead it is not | $6\times10^{-6}$ against $3\times10^9$; $4\times10^8$ |
| Maxwell–Stefan momentum exchange | $2.3\times10^{-16}$ |
| PDE entropy identity $\nabla S\cdot(\partial_sf+B\partial_s\tilde q)=\partial_sF_S$ with area and gravity, central differences | order 2.00; without Dalton forces ($n\ge3$) the residual is $O(1)$ ($\ge2\times10^{-5}$ against $3\times10^{-9}$) |
| trace-liquid probe of T2 Prop. 2.8: liquid acceleration $-(p_2-p_3)g/(\alpha_0\rho_0)$ | $-1.4286\times10^4\dots-1.4286\times10^{10}$ m/s² for $\alpha_0=10^{-2}\dots10^{-8}$ (T2: $-1.43\times10^4\dots$) |
| $\omega_{\rm tl}$ from the two coupling coefficients of the kernels against `trace_liquid_frequency` | 7 digits |
| lock: gas–gas velocity difference decays at $\omega/\tau_\star$ | exact to rounding; pressure difference: order 1 in $\Delta p$ |
| lock bounds the liquid acceleration by $\Delta p\,g/(\alpha_\star\rho_0)$ | $1.4286\times10^4$ m/s² for $\alpha_0=10^{-2}\dots10^{-6}$; without lock up to $1.4\times10^8$ |
| kernels at $\alpha_0=10^{-4}\dots10^{-10}$: admissible, finite, $D^-+D^+=\Delta f+N$ | $6.5\times10^{-15}$ |

## The law and the element pipeline

`law<E...>` (`law.hpp`) takes one EOS per phase, `model_options` and `relaxation<n>`. It satisfies the `SystemLaw` concept of PR #67 (`m`, `n_aux`, `ncp_uses_dq = has_source = (n >= 2)`, `flux`, `nonconservative`, `fluctuations` with the `valid` flag, `source`, `max_speed`, `status` (since WP-L3; `admissible` remains as a member), `magnitude` and their Jacobians, and the static `pointwise_operation_count`); this branch contains #67's head, so the concept is asserted at compile time. `test_bn_system_slab` builds `SystemSlab<bn::law<water, steam, N₂>, N>`:

| Check | Measured |
|---|---|
| rest state, $N=2$, 6 periodic elements, jumps of $\alpha$, $\rho$, $A$ between elements, uniform gas composition, lock declared: $\max_c\lVert R_c\rVert_\infty/U_c$ ($U$ the D17 magnitude) | $2.3\times10^{-16}$ |
| smooth three-phase flow, $N=3$, 8 elements, pressure and velocity relaxation, lock, Dalton forces, 10 slabs at CFL 0.5, KINSOL defaults and D17 scaling | converged, 2.1 Newton/slab, 0 zero-iteration slabs, all states admissible |
| phase masses: $\Delta$totals $-$ residual means (T1 C9) | $3.8\times10^{-16}$ |

All Jacobians are exact, by forward-mode dual numbers (`euler::dual`) through the same templated kernels; branches (absolute values, entropy fix, low-Mach switch, series/recurrence switch) are differentiated on the active branch (T1 C10). Tested against complex-step differentiation (`test_bn_jacobian`): flux $5.7\times10^{-16}$, non-conservative product $1.9\times10^{-15}$, source $5.1\times10^{-15}$, fluctuations $1.8\times10^{-14}$, entropy gradient $2.6\times10^{-15}$ for $n=2,3,4$.

`law::magnitude` (= `unknown_magnitude`) gives the D17 magnitudes $A\alpha_k\rho_k(1,c_k,c_k^2)$ and $\alpha_l$ for the volume fractions (D27 ruling 9). `law::pointwise_operation_count` $=32+48n+24\binom n2+96\binom{n-1}2$ (80, 152, 344, 656 for $n=1\dots4$) is the declared operation count of the pointwise kernels for $\gamma_n$ of D17: an upper bound by inspection, a library function counting as one operation; `SystemSlab` adds its pipeline count (D27 ruling 10).

Rounding test of ruling 10 (`test_bn_rounding`): every entry of flux, non-conservative product, relaxation source (with the lock at the D19 default $\alpha_{\min}$) and both fluctuations, computed in double, against the same kernel in long double from the same input, at 40 random states and faces per $n$. Bound: $\gamma_nT_i$ with $T_i=(|J|U)_i$ ($J$ the exact kernel Jacobian, $U$ the D17 magnitudes; for the fluctuations the Jacobians of both $D^-$ and $D^+$, since an upwinded entry is a cancellation whose own Jacobian vanishes). Measured error$/(u_rT)$ at most 0.9 / 1.8 / 4.9 / 3.3 for $n=1\dots4$; margin $\max\,\text{error}/(\gamma_nT)$ = 0.012, 0.015, 0.014, 0.005.

`element_kernel<N, Mx, Mt>` (`element.hpp`) is the volume and face pipeline for use without `SystemSlab` and for tests: $V=\Pi_N[\partial_\xi I_Mf+I_M(B\,\partial_\xi\tilde q-\tfrac{\Delta s}{2}S)]$ on padded CGL nodes with one EOS evaluation per phase and node, DCT-I and $\Pi_N$ through `stdg::cheb` (D15); `volume_tangent` is its exact directional derivative (order 2.00 against central differences).

## Riemann problems

`test_bn_riemann` runs a first-order explicit path-conservative finite-volume scheme built from `law::fluctuations` on the two-phase problems RP1, RP2, RP3, RP5 of Table 2 of Dumbser, Hidalgo, Castro, Parés, Toro, *FORCE schemes on unstructured meshes II* (Isaac Newton Institute preprint NI09017; read for this WP). That table takes the data from Deledicque–Papalexandris and Schwendeman–Wahle–Kapila; those two papers were not re-read, and their tabulated star states were not available to me. The exact solutions are therefore computed in the test (`tests/bn/bn_riemann_exact.hpp`) from the jump relations of T2 Prop. 5.5(b) across the phase-0 contact (gas mass flux, gas entropy, gas total enthalpy, mixture momentum) and the single-phase wave curves, for the subsonic configuration. Checks of the reference itself: it returns the two Euler star states when $\alpha$ is uniform (Sod: $p^\star=0.30313$), and the computed phase-0 contact speeds ($-0.309$ for RP1, $0.0217$ for RP2) agree with the axis ranges of the published figures.

$L^1$ errors (normalised by the range of the exact solution) at 1600 cells and the smallest order between 400 and 1600 cells:

| Problem | Roe: largest error, order | Rusanov: largest error, order |
|---|---|---|
| RP1 | $3.4\times10^{-3}$, 0.49 | $8.6\times10^{-3}$, 0.51 |
| RP2 (stiffened phase 0) | $4.4\times10^{-3}$, 0.47 | $1.0\times10^{-2}$, 0.49 |
| RP3 | $2.3\times10^{-2}$, 0.47 | $3.7\times10^{-2}$, 0.49 |
| RP5 | $4.1\times10^{-2}$, 0.34 | $2.3\times10^{-2}$, 0.49 |

Order 1/2 is the rate of a first-order scheme at contacts. RP5 with the Roe-type dissipation converges more slowly at this resolution: the phase-0 plateaus next to the contact approach the exact values ($p_0$: 0.9312 / 0.9263 / 0.9240 at 800 / 3200 / 12800 cells, exact 0.9219), with $L^1(p_0)$ halving per factor 4 in cells. No stagnation is seen up to 12800 cells, but this is the case to watch for the convergence error of path-conservative schemes (T2 Remark 9.5).

## Three-phase cases

`test_bn_three_phase`:

- Splitting one gas into two phases with the same EOS and state changes nothing: the $n=3$ solution equals the $n=2$ solution after 40 steps to $2.5\times10^{-14}$ (all three dissipations).
- Water / steam / N₂ shock tube, 7 MPa, 560 K | 5 MPa, 540 K with jumps of the liquid fraction and of the gas composition; Dalton forces, lock, all relaxation processes and mass transfer on (hyperbolic step plus backward-Euler relaxation per cell). 100 and 200 cells: all states admissible; water+steam mass, N₂ mass and total energy conserved to $\le6.3\times10^{-15}$; total momentum equals the boundary pressure impulse to $2.8\times10^{-16}$; total entropy grows in every step; gas–gas slip $\le10^{-5}c_{g,\min}$.

`test_bn_surrogate`: the candidate-(A) water surrogate as the liquid of a three-phase law; adapter equals the native state; dual Jacobians against central differences at order 2.00; a state outside the table is reported as `invalid`.

## In the slab (WP-L3)

`bn/slab_report.hpp` gives the D27 indicators of a slab iterate: $\kappa=\omega\Delta t/\tau_\star$ (max over the evaluated states), $\kappa_\star=u^{1/3}/(100\gamma_n)$ with the slab's operation count, gas slip, smallest $\alpha$, states below $\alpha_{\min}$, `extended` counts. The gate tests `tests/bn/test_l3_*.cpp` and their results (relaxation to equilibrium with conservation and entropy, rest states, convergence orders, RP1 against the exact solution, near-pure interfaces, phase appearance and disappearance, the water / steam / N₂ tube in the slab) are in `docs/gates/L3.md`.

## Limits and open items

- The stiffened-gas liquid pressure is a small difference of large terms: its condition number is $(p+\gamma p_\infty)/p\approx340$ at 7 MPa (a reported note). With the $p\le0$ rule removed (D19), a coarse interpolant no longer leaves the admissible set at moderate density variations: the EOS domain is $p>-p_\infty=-10^9$ Pa.
- **Scaled norm of the lock Jacobian** (`test_bn_trace_liquid`, `scaled_lock_jacobian_norm`): $\lVert\mathrm{diag}(1/U)\,\Delta t\,\partial S/\partial q\,\mathrm{diag}(U)\rVert_\infty$ with $U$ the D17 magnitudes, the lock alone, $\Delta t=\tau_\star$. It is $\kappa=\omega\Delta t/\tau_\star$ times a factor that grows like $1/\bar\alpha$ ($\partial\omega/\partial\alpha_0\approx\omega/\bar\alpha$ enters the volume-fraction rows). At the D19 default $\alpha_{\min}=u^{1/3}$: $\omega\le1.37\times10^3$ (bound $2\alpha_\star/\alpha_{\min}=3.3\times10^3$), norm $1.0\times10^5$ at most, saturated for $\alpha_0\le10^{-8}$ (equal at $10^{-8}$ and $10^{-10}$). At $\alpha_{\min}=10^{-12}$, $\alpha_0=10^{-8}$: $\omega=\kappa=10^6$ and norm $3.1\times10^{11}$; this replaces the earlier figure $5\times10^{11}$, which was this scaled norm, not $\omega\Delta t/\tau_\star$. The dense Newton iteration of the tests converges for $\alpha_0\ge10^{-6}$ with $\alpha_{\min}=10^{-8}$; its failures say nothing about KINSOL with line search and preconditioner. A smaller $\alpha_{\min}$ buys no resolution (ADR 0019 §4) and costs conditioning in proportion to $1/\alpha_{\min}$; $\kappa$ is a reported indicator and does not reject a slab or limit $\Delta t$ (D16, D27).
- Backward Euler on the relaxation alone was tested up to $\Delta t=6.7\times10^{-3}$ s; beyond, mass transfer empties the steam phase in most random samples and the undamped test iteration fails. Phase disappearance by mass transfer was not covered by WP-BN; the slab (KINSOL, D17 scaling) runs it to $\alpha_1=7\times10^{-15}$ with $\Delta t=0.5$ s (`docs/gates/L3.md` §3.3).
- Not done here: resonance (T2 R1, R2), the comparison tests T-R1–T-R5 of T2 §3.6, Riemann problems with supersonic gas relative to the phase-0 contact, RP4 and RP6 of the table above, and published reference data with tabulated star states.

## Rulings (D27, ADR 0027)

The questions this work package raised were decided by the decision authority in D27 (ADR 0027, recorded in PR #124). The code follows the rulings.

1. **Dissipation form: (a)**, phase-wise Roe-type with the analytic C1 spectrum, Dalton terms not in $\Phi$. For $n\le2$ T2 Remark 5.8 does not apply; for $n\ge3$ (a) is a **recorded deviation from T2 Remark 5.8(1)**. L4 adds (c), $\mathsf J^2/s$ with the Dalton terms, and measures (a) against it on composition fronts with gas–gas slip; (b) only if they disagree.
2. **Dalton variant and path: keep.** Oriented variant, coefficient $\alpha_ip_i$, composition linear in mole fractions, closed form. Non-condensables must be ideal gases (D4).
3. **Non-condensable EOS: D4 stands.** $\gamma=7/5$ is a verification EOS. The $c_v(T)$ Chebyshev fit from public data is an L4 deliverable and precedes every L4 case compared with data.
4. **$p_k\le0$: no condition on the sign of $p_k$ (D19).** Implemented: the test is removed from `to_primitive`; for the stiffened gas $p+p_\infty\le0$ is inadmissible through its EOS status.
5. **Lock parameters.** `alpha_min` defaults to $u^{1/3}$ (D19); the lock is mandatory for $n\ge3$; $\tau_\star$ is a declared model input, one value per case, not per slab, set by the case setup from (M4) with equality. Implemented as described under Sources.
6. **Maxwell–Stefan cap: no cap in the default.** Physical diffusivity as data; slip$/c_{g,\min}$ reported; the cap of (M1) is an opt-in declared input, counted where active (L4).
7. **Gas-slip and $\Delta A$ couplings:** not in the dissipation now; part of the L4 comparison of ruling 1.
8. **Status channel:** `SystemLaw` gets `status(q, a)` with the shared status type of ADR 0019 §2 in WP-L3, not in #67. Faces keep `valid`; `face_status` is not in the concept.
9. **D17 magnitude of $\alpha$: its own magnitude, $\alpha_l$.**
10. **Operation count:** an upper bound by inspection, a library function counting as one operation; law count = pointwise count plus pipeline count. Each law gets a rounding test of its residual entries against $\gamma_nT$ (`test_bn_rounding`, above).

**$\alpha_{\min}$ as a conditioning parameter (D27).** Lock rows contain terms $\kappa=\omega\Delta t/\tau_\star$ times the others, with $\omega\le2\alpha_\star/\alpha_{\min}$. Near gas–gas equilibrium the D17 floor resolves the non-lock physics to $100\gamma_n\kappa$, which reaches $u^{1/3}$ at $\kappa^*=u^{1/3}/(100\gamma_n)\approx1.6\times10^6$ for the pointwise count 344 of $n=3$. With $\alpha_{\min}=u^{1/3}$ and $\alpha_\star=10^{-2}$, $\omega\le3.3\times10^3$, so $\kappa<\kappa^*$ for slabs up to about $480\tau_\star$. The default does not change.

**Reported indicators required of L3/L4** (they do not reject a slab and do not limit $\Delta t$, D16):

- $\kappa=\omega\Delta t/\tau_\star$ per slab;
- $\tau_\star\,\omega_{\rm tl}(\alpha_\star)$ of the case (design rule (M4), `trace_liquid_frequency`);
- gas–gas slip$/c_{g,\min}$ (`monitor::gas_slip`).

Not in this work package: option (c), the $c_v(T)$ fit, the Maxwell–Stefan cap and the concept change (L4 / WP-L3). Issue #63 gets the derived cap and the spectral bound with Dalton forces.

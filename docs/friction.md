# Single-phase wall friction, form losses and water transport properties (WP-FRIC)

WP-FRIC, issue #85; roadmap `docs/roadmap-dcd-steady.md` (gate M1), PLAN.md D15–D17, D21, D22. Rulings: D33 (ADR 0033), D30 (ADR 0030), D32 §7 (ADR 0032). Code:

- `include/stdg/euler/friction.hpp`: friction factor, viscosity concept, pointwise sources.
- `include/stdg/euler/source_kernel.hpp`: element source term and its exact tangent.
- `include/stdg/euler/fluctuation.hpp`: face form loss (`fluctuation_options::form_loss`, `form_loss_area`) and its derivative in $K$ (`fluctuations_dK`).
- `include/stdg/eos/transport/`: IAPWS reference equations, Chebyshev surrogates, and the viscosity in the EOS variables $(\rho,e)$. Namespace `stdg::eos::transport`. This is the **one shared place for transport properties**: WP-HS (#96) uses the same headers for the conductivity and the viscosity in the heat-transfer correlations.

Tests: `tests/euler/test_euler_friction.cpp`, `tests/euler/test_euler_friction_pipe.cpp`, `tests/eos/test_transport.cpp`. Reference values: `tools/friction/colebrook_table.py`.

## 1. Equations

Single phase, PLAN.md §2 with $\alpha=1$. Wall friction and form losses are momentum sources per unit length; the energy source is zero.

$$
\partial_tq+\partial_sf+B\,\partial_s\tilde q=\begin{pmatrix}0\\F_w+F_K\\0\end{pmatrix},\qquad
F_w=-A\,\frac{f}{2D_h}\,\rho u|u|,\qquad F_K=-K\,\tfrac12A\rho u_{\rm ref}|u_{\rm ref}|\,\delta_{\rm loss},\quad u_{\rm ref}=\frac{uA}{A_{\rm ref}}.
$$

**Energy.** The wall is at rest, so friction and form losses do no work on the total energy. This is T2 §2.1 (P9: "Friction does no work in the energy equation because the wall is at rest"). The kinetic energy they remove, $-uF\ge0$ per unit length, appears as internal energy. By the Gibbs relation of T2 (2.3), the entropy production is $(-uF)/T\ge0$. This is the consistent treatment of the dissipated work asked for in #85: total energy is conserved, and the dissipation heats the fluid.

**Entropy condition** $u\tau^w\le0$ (T2 P9):
- Wall friction: $uF_w=-A\mu u^2\phi/(2D_h^2)\le0$, since $\mu>0$ and $\phi>0$.
- Element loss: $uF_K=-\tfrac12Ks(\xi)(A/A_{\rm ref})^2q_0|u|^3\le0$ for $K s\ge0$.
- Face loss: $\tfrac12(u_L+u_R)\hat F=\tfrac K2(\bar A/A_{\rm ref})^2\bar A\bar\rho\,\bar u^2|\bar u|\ge0$ for $K\ge0$.

Test `entropy_sign_of_friction_and_losses` checks all three on 2000 random states, including faces with opposite trace velocities. The minimum production is $0$, attained at $u=0$.

## 2. Friction factor

### 2.1 The $u=0$ problem and how it disappears

Write the Darcy friction factor as $f=\phi(\mathrm{Re})/\mathrm{Re}$ with $\mathrm{Re}=\rho|u|D_h/\mu$. Then

$$
F_w=-\frac{A\,\mu\,u\,\phi(\mathrm{Re})}{2D_h^2}.
$$

In laminar flow $\phi=64$ (Hagen–Poiseuille), so $F_w=-32A\mu u/D_h^2$ is **linear in $u$**. The correlation below has $\phi(\mathrm{Re})=64\,(1+T)^{1/12}$ with $0\le T\le(\mathrm{Re}/8)^{12}(\mathrm{Re}/37530)^{24}$. Hence:

- $\phi(0)=64$;
- $\phi'(0)=0$;
- $\phi$ is at least $C^{35}$ at $\mathrm{Re}=0$, and $\phi$ is analytic for $\mathrm{Re}>0$.

So $F_w$ is at least $C^{35}$ in $u$ at $u=0$, odd in $u$, and $\partial F_w/\partial q_1=-32A\mu/(D_h^2q_0)$ at rest. There is no regularization, no $|u|+\epsilon$ and no hand-picked threshold.

When the bound on $T$ is below $u_{\rm round}/2$ (that is, for $\mathrm{Re}\lesssim600$), $1+T$ rounds to $1$. In that case the turbulent terms are not evaluated and $\phi=64$ to the last bit. This is an exact floating-point statement, not a tolerance (D16).

Tests:
- `rest_state_and_flow_reversal`: the source is exactly zero at $u=0$; it is odd bitwise in every regime; its Jacobian is finite and equals the laminar value at $u=0$.
- `laminar_limit_is_exact`.

### 2.2 Correlation

Churchill (1977) all-regime formula (Darcy form):

$$
f=8\Big[\big(\tfrac{8}{\mathrm{Re}}\big)^{12}+(A_t+B)^{-3/2}\Big]^{1/12},\qquad
B=\big(\tfrac{37530}{\mathrm{Re}}\big)^{16},
$$

where $r=\varepsilon/D_h$ is the relative roughness (input: absolute roughness $\varepsilon$, constant per element; $D_h(\xi)$ is a Chebyshev series). Two turbulent terms $A_t$ are implemented:

| `friction_correlation` | $A_t$ | Status |
|---|---|---|
| `churchill_colebrook` (default) | $(8/f_C)^8$ with $f_C$ the exact Colebrook solution | recommended (decision 1) |
| `churchill_1977` | $\big[2.457\ln\big(1/((7/\mathrm{Re})^{0.9}+0.27r)\big)\big]^{16}$ | Churchill as published |

Colebrook: $1/\sqrt{f_C}=-2\log_{10}\big(r/3.71+2.51/(\mathrm{Re}\sqrt{f_C})\big)$, the form printed in Benavides-Muñoz (2024), Eq. (8), the source that was read (D30 §2.3, D33). The constant is `colebrook_c = 3.71` in `friction.hpp`. Colebrook (1939) was not read; if it is read and prints 3.7, the constant is changed without a new decision (ADR 0033 §5). In the fully rough limit the change from 3.7 to 3.71 moves $f$ by $6\cdot10^{-4}$ of itself, far below the roughness assumption U2.

For large $\mathrm{Re}$, $f\to8A_t^{-1/8}$, so `churchill_colebrook` *is* Colebrook in turbulent flow. Churchill's own interpolation (the $B$ term and the laminar term) connects it to the laminar law. The construction keeps the published Churchill transition. Only the turbulent asymptote is replaced, by the equation that Churchill's $A$ term approximates.

**Colebrook solved exactly.** The equation is solved in $v=r/3.71+2.51x/\mathrm{Re}$, with $x=1/\sqrt{f_C}$. Write $h(v)=v-a+bk\ln v$, with $a=r/3.71$, $b=2.51/\mathrm{Re}$ and $k=2/\ln10$. Then:

- $h$ is increasing and concave, with $h(a)<0<h(1)$, so the root is unique for $0\le r<3.71$;
- Newton from $v=1$ lands left of the root and then increases monotonically;
- the iteration stops when an iterate no longer increases, which is the round-off floor (no tolerance);
- $x=-k\ln v$ avoids the cancellation in $(v-a)/b$ at full roughness.

Derivatives come from one Newton correction in dual or complex arithmetic, which is the implicit function theorem. Against 50-digit mpmath values (`tools/friction/colebrook_table.py`, 36 points, $\mathrm{Re}=4\cdot10^3$–$10^8$, $r=0$–$0.05$), the maximum relative error is $6.7\cdot10^{-16}$. The table was regenerated with the constant 3.71.

### 2.3 Error against Colebrook (the "Moody" values)

The Moody chart is the graph of the Colebrook equation, so "tabulated Moody/Colebrook values" means Colebrook values here. The table gives the maximum of $|f/f_C-1|$ over $\mathrm{Re}\in[\mathrm{Re}_{\min},10^8]$ (3000 log-spaced points, `tools/friction/deviation_table.py`; the test `friction_factor_against_colebrook` checks the 36 table points and the closed-form identity of the `churchill_colebrook` deviation):

| $r$ | Churchill 1977, $\mathrm{Re}\ge4000$ | Churchill 1977, $\mathrm{Re}\ge10^4$ | churchill_colebrook, $\mathrm{Re}\ge4000$ | churchill_colebrook, $\mathrm{Re}\ge10^4$ |
|---|---|---|---|---|
| 0 | 1.7 % | 1.5 % | 1.7e-4 | 5e-10 |
| 1e-6 | 1.7 % | 1.2 % | 1.7e-4 | 5e-10 |
| 1e-4 | 1.7 % | 0.62 % | 1.7e-4 | 5e-10 |
| 1e-3 | 2.0 % | 0.96 % | 2.1e-4 | 3e-10 |
| 1e-2 | 3.1 % | 2.2 % | 9.0e-4 | 1e-10 |
| 0.05 | 2.7 % | 1.8 % | 2.9 % (at Re = 4000) | 1e-8 |

The worst Churchill-1977 error in smooth pipes is at $\mathrm{Re}=10^8$ (1.5 %). Reactor coolant pipes reach $\mathrm{Re}\sim10^7$–$10^8$, and against the 1 % target (D21) this is the main reason for the default.

Below $\mathrm{Re}\approx4000$, both correlations follow Churchill's interpolation; Colebrook is not defined as a physical law there. The transition is smooth: `friction_factor_is_smooth_across_transition` shows that the second difference of $\ln f$ in $\ln\mathrm{Re}$ is grid-converged at about 26, with no kink.

## 3. Form losses

**Reference area (D33).** Every loss coefficient $K$ is given with its reference area $A_{\rm ref}$, the area at which its dynamic head is taken. It removes $K\rho u_{\rm ref}|u_{\rm ref}|/2$ of stagnation pressure, with $u_{\rm ref}=\dot m/(\rho A_{\rm ref})$. Acting on the local area $A$, the momentum source is

$$
F_K=-A\,K\,\tfrac12\rho u_{\rm ref}|u_{\rm ref}|=-\tfrac K2\Big(\frac{A}{A_{\rm ref}}\Big)^2q_1|u|.
$$

For $A_{\rm ref}=A$ this is the convention of T6 Def 3.1 row (M) for junction ports, so pipe-internal and junction losses are the same quantity. There is no default reference area: a face loss without `form_loss_area` and an element loss without `loss_area` are rejected.

**Placement (D33, ADR 0033 §2).** A loss sits where it acts.

| Placement | API | Used for (D23, ADR 0023 §2) |
|---|---|---|
| Element loss density, for a loss distributed over a length | `friction_geometry::loss_coefficient`, `loss_area`, `loss_shape` | C3 (distributed over the active core length), spacer grids as a smeared loss |
| Face loss with the stationary-wave correction, for a component at an element boundary inside a pipe | `fluctuation_options::form_loss`, `form_loss_area` | C2 (core inlet); the steam generator coefficient, half at the tube inlet and half at the tube outlet, where these ends lie inside a pipe |
| Node row (M) of T6, for a loss at a junction | `node_form_loss` | C1 (inlet nozzle to downcomer), C4 (outlet nozzle), the bypass |

**Element loss.** The loss density is $K s(\xi)$, with the shape $s$ a Chebyshev series and $\int_{-1}^1s\,d\xi=1$; the default shape is uniform, $s=1/2$ (`uniform_shape`). The term $-Ks(\xi)(A/A_{\rm ref})^2q_1|u|/2$ is evaluated in the element volume term ($\xi$-form, so the element length cancels).

**Face loss.** Set `fluctuation_options::form_loss = K` and `form_loss_area = A_ref` for that face. The face value is $\hat F=\tfrac K2(\bar A/A_{\rm ref})^2\bar A\bar\rho\bar u|\bar u|$, with arithmetic means of the traces. It enters the momentum component of $D^-+D^+$ (split equally), so it is the non-conservative product of a Dirac source. It also enters the corrected pressure jump of the dissipation: $\Delta p^*\mathrel{+}=\hat F/\bar A$.

**Node loss.** `node_form_loss(mdot, rho, K, A_ref)` is the stagnation-pressure loss $\Delta p_K=K\dot m|\dot m|/(2\rho A_{\rm ref}^2)$ of a junction port, signed with the flow, for the node row (M) of T6. The node residual itself belongs to the junction work (T6, WP-JUNC); this function fixes the convention and the derivative.

**Why the face correction is needed.** Without it, the Roe-type dissipation treats the loss-balancing pressure jump as an acoustic wave. Its momentum dissipation $\approx2M\Delta p$ then makes the steady loss wrong at $O(M)$. The measured error was $9.8\cdot10^{-4}$ at $M=1.6\cdot10^{-3}$; this is the defect of T6 Num 2.4. With the correction, the jump is a stationary wave, exactly as the hydrostatic jump is (docs/euler.md). The remaining defect comes from the isenthalpic density change across the loss and is $O(M^2)$: $6.9\cdot10^{-7}$ at $M^2=2.5\cdot10^{-6}$.

At rest $\hat F=0$, and the fluctuations agree bitwise with $K=0$, so well-balancing is untouched (test `sources_vanish_at_hydrostatic_rest_with_gravity`).

Area jumps are not pipe-internal losses. T6 decision 3 puts them in two-port nodes with their own loss rows.

**Derivative with respect to $K$ (D33).** A calibrated loss coefficient is an unknown of the steady solve (D21, D22, T8 §8), so the kernels expose the exact derivative of the residual with respect to $K$. All three sources are linear in $K$:

| Placement | Function | Implementation |
|---|---|---|
| element | `source_kernel::add_loss_derivative(U, geo, fg, out)` | $\Pi_N\mathcal I_M\big[\tfrac12s(\xi)(A/A_{\rm ref})^2q_1|u|\big]$ on the padded grid of the source; independent of $K$ and of the viscosity |
| face | `fluctuations_dK`, `element_kernel::face_loss_derivative` | the fluctuations in dual arithmetic with $K$ seeded, at the $M_t+1$ CGL $\tau$-nodes, then $\Pi_N$ |
| pointwise | `form_loss_dK`, `face_form_loss_dK`, `node_form_loss_dK` | the source with $K=1$ |

`form_loss`, `face_form_loss` and `node_form_loss` take $K$ as the scalar type of the state, so a complex step in $K$ runs through the same formula (test `loss_coefficient_derivatives_against_complex_step`).

**Admissibility.** $K\ge0$ (or $Ks(\xi)\ge0$ at the CGL nodes) gives non-negative production. T6 Rem 3.8 allows negative port coefficients at junctions when the node total is non-negative. Pipe-internal losses have a single stream, so $K\ge0$ is the condition.

## 4. Discretization

`source_kernel<N, Mx, Mt>::add_volume_source` adds

$$
V_{\rm src}=\Pi_N\Big[\mathcal I_M\Big(-\tfrac{ds}{d\xi}F_w-F_K^\xi\Big)\Big]
$$

to the momentum row of the element volume term.
- The term is evaluated on the same padded tensor CGL grid as the flux: one viscosity evaluation per node and no EOS call, because $\rho,u,e$ come from $q$.
- It is returned by DCT-I and projected with $\Pi_N$ (T1 C5/C8, as for the rational terms of `element_kernel`).
- `add_volume_source_tangent` is the exact directional derivative, through `dual<1>`.

Inputs per element (`friction_geometry`):
- `ds_dxi` (half the element length for an affine element);
- `hydraulic_diameter` (series);
- `roughness`;
- `loss_coefficient` $K$, `loss_area` $A_{\rm ref}$ and `loss_shape` $s(\xi)$;
- `wall_friction` (on/off).

The slab of L1-B (#67, under revision) adds `add_volume_source` and its tangent next to `element_kernel::volume_term`, and passes `form_loss` and `form_loss_area` per face to `face_fluctuations`; a calibrated $K$ adds the columns of `add_loss_derivative` or `face_loss_derivative`. Nothing else changes in the slab. The kernels report the worst status; an invalid viscosity, $D_h\le0$ or an inadmissible state gives `eos_status::invalid`.

## 5. Exact Jacobians

All pointwise functions are templates over $X\in\{\texttt{real},\ \texttt{dual<n>},\ \texttt{std::complex<real>}\}$. `dual.hpp` gained `log`, `exp` and `pow`.

| Check | Result |
|---|---|
| $\phi'(\mathrm{Re})$, dual against complex step ($h=10^{-30}\mathrm{Re}$), $\mathrm{Re}=1$–$10^9$, both correlations, 4 roughnesses | $8.8\cdot10^{-15}$ |
| $\partial F_w/\partial q$, dual against complex step, 400 random states with $\lvert u\rvert$ over 12 decades, both signs and $u=0$, constant and state-dependent viscosity | $4.4\cdot10^{-15}$ (scaled) |
| `add_volume_source_tangent` against fourth-order differences of `add_volume_source` | $2\cdot10^{-12}$ |
| Face loss: `fluctuation_jacobian` against fourth-order differences | $<10^{-7}$ (truncation of the difference) |
| $\partial F_K/\partial K$ (element, face, node), closed form against complex step in $K$, 200 random states | $4.1\cdot10^{-16}$ |
| `fluctuations_dK` (Roe, Rusanov) against the affine difference $(D(2.7)-D(0.7))/2$ | $1.1\cdot10^{-16}$ of $\lvert D\rvert$ |
| `add_loss_derivative` against the affine difference of `add_volume_source` | $9.4\cdot10^{-17}$ of $\lvert V_{\rm src}\rvert$ |
| $\lambda_2$ partials in $(\rho,T,c_p,c_v,(\partial\rho/\partial p)_T,\mu)$, `dual<6>` against complex step, 31 states | $4.1\cdot10^{-15}$ (scaled) |

The complex step is an independent route: the complex arithmetic runs through the same formula, with $|u|$ continued as $u\,\mathrm{sign}(\mathrm{Re}\,u)$, and does not use the analytic partials.

## 6. Verification against closed-form solutions

**Steady pipe (Fanno).** Constant area, adiabatic, constant viscosity. $G=\rho u$ is constant, so $\mathrm{Re}$ and $f$ are constant along the pipe. For a stiffened gas with $\pi=p+p_\infty$ the steady equations are those of an ideal gas in $\pi$, and the Fanno line is closed-form:

- distance to choking: $fL^*/D=\frac{1-M^2}{\gamma M^2}+\frac{\gamma+1}{2\gamma}\ln\frac{(\gamma+1)M^2}{2+(\gamma-1)M^2}$;
- $\pi\propto M^{-1}(2+(\gamma-1)M^2)^{-1/2}$;
- $\rho\propto M^{-1}(2+(\gamma-1)M^2)^{1/2}$.

These follow from constant mass flux, the momentum balance with the friction source, and constant total enthalpy; the discrete convergence to them below is the check. The textbook form (A.H. Shapiro, *The Dynamics and Thermodynamics of Compressible Fluid Flow*, 1953) was not read for this WP. As $M\to0$ the Fanno drop tends to Darcy–Weisbach, $\Delta p=f\frac LD\frac12\rho u^2$.

Steady DG solution (`test_euler_friction_pipe`):
- Kernels: `element_kernel` plus `source_kernel`.
- Elements: $N=3$, 8 elements.
- Boundaries: exact inlet and outlet states as upwind ghost states.
- Fluid: water-like stiffened gas ($\gamma=4.4$, $p_\infty=6\cdot10^8$ Pa), 15.5 MPa, $u=2$ m/s.
- Root: Newton to its round-off floor.

| Case | $\Delta p$ discrete [Pa] | $\Delta p$ Fanno [Pa] | $\lvert\Delta p-\Delta p_{\rm exact}\rvert$ | Fanno vs Darcy–Weisbach | order in $u$ |
|---|---|---|---|---|---|
| laminar, Re = 1e3 | 9600.12166 | 9600.12166 | 10 $u_{\rm round}(p+p_\infty)$ | 1.3e-5 | 2.00 |
| smooth, Re = 1e6 | 8733.88529 | 8733.88528 | 17 $u_{\rm round}(p+p_\infty)$ | 1.2e-5 | 2.00 |
| rough, Re = 5e5, r = 1e-3 | 15176.8589 | 15176.8589 | 9 $u_{\rm round}(p+p_\infty)$ | 1.7e-5 | 2.00 |

The discrete pressure drop equals the closed form to the round-off of a stiffened-gas pressure computed from conservative variables. The difference to incompressible Darcy–Weisbach is the compressibility of the exact solution, $O(M^2)$; the measured order in $u$ is 2.00 at fixed Re and $fL/D$. At hot-leg velocities (about 15 m/s) this is about $7\cdot10^{-4}$, and it is part of the model, not an error.

**Convergence order with the friction source.**
- Ideal gas, $M_1=0.3$, over half the choking length (strongly varying state), $N=2$.
- Maximum nodal error of $p$ relative to $\Delta p$: $1.1\cdot10^{-4}$, $1.6\cdot10^{-5}$, $2.1\cdot10^{-6}$ for 4, 8, 16 elements.
- Orders 2.79 and 2.89; the expected order is $N+1=3$.

**Form losses.** No wall friction, $K=2.5$, water at $u=3$ m/s:
- $A_{\rm ref}=A$: face loss $\Delta p/(K\rho u^2/2)-1=6.9\cdot10^{-7}$, element loss $4.1\cdot10^{-6}$, against $M^2=2.5\cdot10^{-6}$;
- $A_{\rm ref}=A/2$ ($u_{\rm ref}=2u$): face loss $\Delta p/(K\rho u_{\rm ref}^2/2)-1=3.0\cdot10^{-5}$, element loss $1.6\cdot10^{-5}$, against $M_{\rm ref}^2=10^{-5}$;
- all are $O(M_{\rm ref}^2)$, the compressibility of the jump.

**Rest with gravity.** In an inclined pipe with a hydrostatic state, the volume term with the sources added is bitwise equal to the one without. The face fluctuations with $K=4$ are bitwise equal to those with $K=0$.

## 7. Transport properties (`stdg::eos::transport`)

IF97 has no transport properties. The ones used here are:

- **Viscosity:** IAPWS R12-08, *Release on the IAPWS Formulation 2008 for the Viscosity of Ordinary Water Substance* (2008). Eqs. (10)–(12), with $\mu_2=1$ as recommended for industrial use (§3); the critical enhancement exceeds 2 % only for 645.91–650.77 K and 245.8–405.3 kg/m³ (Eq. 13).
- **Thermal conductivity:** IAPWS R15-11, *Release on the IAPWS Formulation 2011 for the Thermal Conductivity of Ordinary Water Substance* (2011). Eqs. (15)–(24), with the industrial $\zeta(T_R,\rho)$ of Eq. (25), Table 6, and the clamps of footnote 2.

Both releases were read; the PDFs are from iapws.org and the coefficients were typed from them.

**Representation (D15).** The background terms are stored as Chebyshev series:

- In $x=T^*/T$ and $y=\rho/\rho^*$, $\ln(\mu/\mu^*)=\ln\mu_0(x)+y\,P(x-1,y-1)$, where $P$ is a polynomial. So $\ln\mu$ is a polynomial of degree 7 in $y$, and $\ln(\lambda_0\lambda_1)$ is a polynomial of degree 6 in $y$. Both are analytic in $x$.
- `log_surrogate` interpolates $\ln$ of the property on the tensor CGL grid, with exactly that degree in $y$. The degree in $x$ is doubled until the two highest coefficient rows fall below $(n_x+1)u_{\rm round}\max|c|$. This is a plateau criterion from the arithmetic, not a tolerance.
- Default box: $T\in[273.15,1173.15]$ K, $\rho\in[0,1250]$ kg/m³. Outside the box, the status is `extrapolated`.

The critical enhancement $\lambda_2$ needs $c_p$, $c_v$ and $(\partial\rho/\partial p)_T$ from the EOS. It is evaluated pointwise from those (`iapws::critical_enhancement`) and is not stored. It is templated on the scalar type (real, complex, `dual<n>`), as the background terms are; this version was taken over from PR #118 (D32 §7), with the clamps of footnote 2 kept. A caller that carries the EOS outputs as dual numbers therefore gets the exact derivatives of $\lambda$ from this one place. At PWR primary liquid states (15.5 MPa, 560–590 K) $\lambda_2$ is 0.81 % to 1.42 % of $\lambda$ (test `critical_enhancement_derivatives_against_complex_step`), so it is kept.

`water_viscosity_of_state<EOS>` composes $\mu(\rho,T)$ with $T(\rho,e)$ of a thermodynamic EOS (candidate A: `surrogate_a::entropy_eos`) and returns $\mu,\mu_\rho,\mu_e$ for the friction kernels.

| Check (`test_transport`) | Result |
|---|---|
| R12-08 Table 4 (11 points) | within half a unit of the 6th decimal (μPa s) |
| R15-11 Table 4 (λ₂ = 0), Table 5 (λ₀, λ₁) | within half a unit of the last printed digit |
| R15-11 Tables 7–9 (industrial, with the printed $c_p,c_v,\zeta,\mu$) | λ 3.1e-9, λ₂ 1.9e-8, μ 2.0e-9, ζ(T_R) 2.2e-9 |
| Surrogate degrees | (32, 7) viscosity, (32, 6) conductivity |
| Surrogate error, validation grid | 2.8e-14, 3.7e-14 (round-off bound 1.2e-13, 1.4e-13) |
| Surrogate partials against complex step of the reference | 7.7e-12 (scaled) |
| $\mu(\rho,e)$ via candidate (A) against the reference at $T(\rho,e)$ | 7.2e-15; partials against differences 1e-8 |

### 7.1 Jumps at the density-range boundaries of Eq. (25)

The industrial $\zeta(T_R,\rho)$ of R15-11 Eq. (25) uses one of five coefficient sets of Table 6, chosen by the density range of Eq. (26) ($\bar\rho\le0.310559006$, $0.776397516$, $1.242236025$, $1.863354037$, i.e. 100, 250, 400 and 600 kg/m³). The pieces join only to the accuracy of the fit, so $\lambda_2$ and its derivatives jump at those densities. `critical_enhancement` evaluates and differentiates the active piece (a frozen branch); `zeta_range` and `zeta_reference_on_range` expose the pieces.

The jumps are kept as IAPWS specifies them (D38, ADR 0038): no smoothing, ranges as half-open intervals (a boundary density belongs to the lower range), derivatives exact on the active piece. The index $j$ of the range that was used is returned next to $\lambda$ (`enhancement_parts::range`, `conductivity_with_range`), for the failure reports and the M1/M2 gate reports of ADR 0038 §2.

Measurement (test `zeta_range_boundary_jumps`, a report; nothing is asserted on the sizes): at each boundary density $\rho_b$, both pieces are evaluated at the same state $(\rho_b,T)$ with IF97 inputs (region 1 up to 623.15 K, region 3 above), for liquid states with $273.15\le T\le650$ K in steps of 0.05 K (for $T<T_c$: $\rho_b\ge\rho'(T)$; for $T\ge T_c$: $\rho_b>\rho_c$). The background $\lambda_0\lambda_1$ is continuous, so the jump is that of $\lambda_2$. Derivatives: exact partials of $\lambda_2$ (`dual<6>`) times the derivatives of the IF97 inputs, which are continuous across the boundary.

| Boundary | $\rho_b$ [kg/m³] | Liquid states | $\max\lvert[\lambda]\rvert/\lambda$ | $\max\lvert[\partial_\rho\lambda]\rvert/\lvert\partial_\rho\lambda\rvert$ | $\max\lvert[\partial_T\lambda]\rvert/\lvert\partial_T\lambda\rvert$ |
|---|---|---|---|---|---|
| 0/1 | 100 | none | – | – | – |
| 1/2 | 250 | none | – | – | – |
| 2/3 | 400 | 646.05–650 K (80) | $2.7\cdot10^{-6}$ | $7.3\cdot10^{-5}$ | $3.4\cdot10^{-6}$ |
| 3/4 | 600 | 616.35–650 K (674) | $4.7\cdot10^{-6}$ | $8.0\cdot10^{-5}$ | $1.5\cdot10^{-4}$ |

(The last figure was printed as $1.8\cdot10^{-4}$ in the first version of this section; the test gives $1.48\cdot10^{-4}$, which is also what the independent program of ADR 0038 E2 finds.)

**Vapour side** (ADR 0038 §4, E3): the same measurement for vapour and low-density supercritical states, $273.15\le T\le800$ K in steps of 0.05 K (for $T<T_c$: $\rho_b\le\rho''(T)$; for $T\ge T_c$: $\rho_b<\rho_c$), IF97 region 2 or 3 as confirmed by a $p$–$T$ evaluation. $\partial_T\lambda$ passes through zero on this side, so the derivative jumps are scaled by $\lambda/\rho$ and $\lambda/T$ instead of by the derivative (the ratio to the derivative itself reaches 0.6).

| Boundary | $\rho_b$ [kg/m³] | Vapour states | $\max\lvert[\lambda]\rvert/\lambda$ | $\max\rho\lvert[\partial_\rho\lambda]\rvert/\lambda$ | $\max T\lvert[\partial_T\lambda]\rvert/\lambda$ |
|---|---|---|---|---|---|
| 0/1 | 100 | 617.00–800 K (3661) | $3.3\cdot10^{-5}$ (at 661.6 K) | $2.1\cdot10^{-4}$ | $3.3\cdot10^{-4}$ |
| 1/2 | 250 | 646.20–800 K (3077) | $1.0\cdot10^{-6}$ | $1.0\cdot10^{-3}$ | $1.2\cdot10^{-5}$ |
| 2/3 | 400 | none | – | – | – |
| 3/4 | 600 | none | – | – | – |

On the liquid side the same scaling gives at most $7.8\cdot10^{-5}$ ($\rho$) and $1.8\cdot10^{-4}$ ($T$), both at the 400 kg/m³ boundary. Pressurizer steam ($\rho''=102.07$ kg/m³ at 618.01 K) is 2 % above the 100 kg/m³ boundary; steam at 15.512 MPa and 619.15 K lies on it, with a jump of $2.3\cdot10^{-5}$ of $\lambda$ (ADR 0038 E4).

The round-off bound of $\lambda$ is about $16u\approx1.8\cdot10^{-15}$ relative. Every measured jump exceeds it by many orders. **No smoothing is added**: ruling D38 (ADR 0038, recorded in PR #136) keeps the jumps, because the largest one, $3.3\cdot10^{-5}$ of $\lambda$, is more than 400 times below the 1 % targets, a blend would need a width that no source gives (D16), and a converged state is exactly a root with the standard's $\lambda$. The question is decided again only if a boundary failure is observed in a gate run, or before a claim on a near-critical transient (candidate: one smooth $\zeta(T_R,\rho)$ from IAPWS-95 as a Chebyshev series, not a blend). For orientation: PWR primary liquid at 15.5 MPa and 560–590 K (688–752 kg/m³, IF97) lies inside range 4, away from both boundaries. The 600 kg/m³ boundary is crossed by liquid between 616 and 650 K; saturated liquid at the pressurizer state of D35 (618.01 K) has $\rho'=594.1$ kg/m³ (IF97), 1 % below it, so slightly subcooled pressurizer or surge-line liquid can lie on either side. A Newton iteration whose iterates cross a boundary sees a jump of the residual of this relative size.

**WP-HS coordination.** WP-HS (#96) uses `stdg::eos::transport` for:
- $\mu$, via `water_viscosity()` or `iapws::viscosity`;
- $\lambda=\lambda_0\lambda_1+\lambda_2$, via `water_conductivity_background()` and `iapws::critical_enhancement` (templated: real, complex and dual).

It keeps no second copy of the coefficients (D32 §7: `stdg::heat::water` is deleted when PR #118 is rebased on this one).

## 8. Rulings (D33, ADR 0033)

The five decisions requested in this PR were ruled in PR #126 (D33, with D30 and D32 §7).

| # | Item | Ruling | Where |
|---|---|---|---|
| 1 | Friction correlation | `churchill_colebrook` default, `churchill_1977` selectable; T9-D7 uses the same function | §2.2 |
| 2 | Placement of form losses | element density for distributed losses, face loss with the stationary-wave correction at an element boundary, node row (M) at a junction; every $K$ with its reference area and an exact $\partial/\partial K$ | §3 |
| 3 | Transport properties | Chebyshev surrogates of $\ln\mu$ and $\ln(\lambda_0\lambda_1)$ in $(T^*/T,\rho/\rho^*)$, $\lambda_2$ pointwise and templated; `stdg::eos::transport` is the only place | §7 |
| 4 | Laminar constant | 64 at M1 and M2; a per-pipe constant comes with the natural-circulation work | §2.1 |
| 5 | Colebrook constant | 3.71, the value in the source that was read (D30 §2.3) | §2.2 |

The measurement of the Eq. (25) range jumps (ADR 0032 §7) is §7.1; it was ruled in D38 (ADR 0038): the jumps are kept.

## 9. Limitations and open items

- The wall viscosity correction of heated walls ($\mu/\mu_w$ factors) is not included. It belongs with WP-HS correlations if needed.
- Two-phase friction is WP-CLOS / T9.
- The industrial $\zeta(T_R,\rho)$ of R15-11 Eq. (25) is piecewise in density, and the pieces join only to the accuracy of the fit (jumps measured in §7.1, kept by D38, not smoothed). Derivatives of $\lambda_2$ are exact on the active piece.
- The node row (M) of T6 is not implemented here; `node_form_loss` fixes its loss term and derivative.
- Slab-level tests (null transient with friction, KINSOL root of the steady residual) need L1-B (#67).

## References

Read for this WP:
- IAPWS R12-08 (2008), Release on the IAPWS Formulation 2008 for the Viscosity of Ordinary Water Substance, iapws.org.
- IAPWS R15-11 (2011), Release on the IAPWS Formulation 2011 for the Thermal Conductivity of Ordinary Water Substance, iapws.org.
- H.M. Benavides-Muñoz, *Modification and Improvement of the Churchill Equation for Friction Factor Calculation in Pipes*, Water 16 (2024) 2328, doi:10.3390/w16162328 (open access). Eqs. (12)–(14) reproduce Churchill (1977); Eq. (8) gives Colebrook–White with the constant 3.71.

Not read (cited through the source above, or for context only):
- S.W. Churchill, *Friction-factor equation spans all fluid-flow regimes*, Chem. Eng. 84(24) (1977) 91–92.
- C.F. Colebrook, *Turbulent flow in pipes, with particular reference to the transition region between the smooth and rough pipe laws*, J. Inst. Civil Eng. 11 (1939) 133–156.
- L.F. Moody, *Friction factors for pipe flow*, Trans. ASME 66 (1944) 671–684.
- A.H. Shapiro (1953), see §6.

# T4 — Point kinetics, decay heat and poisoning in time-DG

Status: draft for adversarial review. Spec: issue #9; plan: `PLAN.md` D9, §3b. Needed by L2b.
Companion checks: `docs/theory/checks/t4_*.py` (Python, SymPy/mpmath/NumPy/SciPy; not part of the C++ build).

Labels used throughout: **Definition**, **Proposition** (proved here), **Proposition (cited)**, **Conjecture**,
**Remark**. Results found only by the numerical checks are said so explicitly. "[to verify]" marks a reference or a
fact that I believe but could not check from the sources available while writing.

All nuclear data in this chapter (delayed-neutron parameters, yields, half-lives, cross sections) appear **only** as
illustrative test data for the checks. They are textbook-level numbers, are flagged where used, and must be replaced
by evaluated data (and verified) before any production use. No coefficient of ANSI/ANS-5.1 is reproduced.

---

## 0. Scope, notation and the time-DG setting

### 0.1 What is solved

The reactor-kinetics block adds to the monolithic slab residual a small ODE system for the state

$$
y(t)=\big(n,\;d_1,\dots,d_G,\;\iota,\chi,\pi,\varsigma,\;h_1,\dots,h_J,\;\text{actinide chain}\big)^{\top}\in\mathbb R^{m},
$$

namely the reactor amplitude $n$, scaled delayed-neutron precursors $d_i$, I-135/Xe-135 and Pm-149/Sm-149 in
reactivity units, and decay-heat group powers $h_j$. It is coupled to the fluid and heat-structure unknowns
through (i) the reactivity $\rho$ (feedback from temperatures, densities, boron) and (ii) the heat source
(fission power plus decay heat). Everything is advanced in the same implicit time slabs, with the same upwind
DG-in-time discretisation and in the same KINSOL residual, as the PDE part.

### 0.2 Slab, trial space, DG(N)

Slab $I_n=[t_n,t_{n+1}]$, $h=t_{n+1}-t_n$, local coordinate $s=(t-t_n)/h\in[0,1]$. (T1/#6 uses a reference interval
$\xi\in[-1,1]$; $\xi=2s-1$. T1 is not merged at the time of writing; I use $s\in[0,1]$ because the Radau/Gauss
formulas below are standard on $[0,1]$. Nothing here depends on this choice.)
$\mathbb P_N$ is the space of polynomials of degree $\le N$ in $s$; the trial space is $\mathbb P_N^m$ written in the
Chebyshev basis $T_k(2s-1)$, $k=0..N$ ("Chebyshev-native"; the Chebyshev–Gauss–Lobatto (CGL) nodal values and the
Chebyshev coefficients are related by an invertible, well-conditioned transform).

**Definition (upwind DG(N) in time).** For $E\dot y=F(t,y)$ with a diagonal $E\ge 0$ (see §1.1 for why a
non-identity $E$ is useful), find $u\in\mathbb P_N^m$ such that, with $u^-_n:=y_n$ the end value of the previous slab,

$$
\int_{I_n}\big(E\dot u-F(t,u)\big)\cdot v\,dt+E\big(u(t_n^{+})-u^-_n\big)\cdot v(t_n^{+})=0\qquad\forall v\in\mathbb P_N^m,
\qquad y_{n+1}:=u(t_{n+1}^-). \tag{0.1}
$$

This is the strong form with the upwind (previous-slab) flux; integrating by parts gives the usual weak form
$-\int u\cdot\dot v+u(t^-_{n+1})v(t_{n+1})-u_n^-v(t_n^+)=\int Fv$. In $s$ with the test space $\mathbb P_N$ the choice of test
basis (Legendre, Lagrange, ...) is immaterial as long as the integrals are exact; it matters for the *quadrature*
variants of §5.4, which is where this chapter makes binding recommendations.

Only the time derivative of the state enters the jump term. If $E_{ii}=0$ (algebraic row, §5.5) the row has no jump term.

---

## 1. Governing equations

### 1.1 Point kinetics with $G$ delayed groups

**Definition (model).** With amplitude $n(t)$ (dimensionless, $n=1$ in the reference state), reactivity
$\rho=(k-1)/k$ (dimensionless; $1\ \text{pcm}=10^{-5}$), prompt-neutron generation time $\Lambda$ [s],
(effective) delayed fractions $\beta_i$ and decay constants $\lambda_i$ [1/s], $\beta=\sum_i\beta_i$, and an external
source $q$ [1/s, in units of $n$]:

$$
\dot n=\frac{\rho-\beta}{\Lambda}\,n+\sum_{i=1}^{G}\lambda_i c_i+q,\qquad
\dot c_i=\frac{\beta_i}{\Lambda}\,n-\lambda_i c_i .
\tag{1.1}
$$

(Hetrick, *Dynamics of Nuclear Reactors*; Keepin, *Physics of Nuclear Kinetics*; Ott & Neuhold, *Introductory
Nuclear Reactor Dynamics* — standard form.) The coefficients $\Lambda,\beta_i,\lambda_i$ are adjoint-weighted effective
values supplied as input; $\Lambda=\ell/k$ with $\ell$ the prompt lifetime.

**Scaled precursors (recommended code variable).** Put $d_i:=\Lambda c_i$ [s]. Then

$$
\Lambda\dot n=(\rho-\beta)\,n+\sum_i\lambda_i d_i+\Lambda q,\qquad \dot d_i=\beta_i\,n-\lambda_i d_i .
\tag{1.2}
$$

This is $E\dot y=F$ with $E=\mathrm{diag}(\Lambda,1,\dots,1)$. Reasons: (i) the system matrix is $O(1)$-bounded in the
slow rows and has no $1/\Lambda$ blow-up as $\Lambda\to0$ (§5.5); (ii) the residual rows are of comparable magnitude
($\Lambda\dot n\sim\beta n$, $\dot d_i\sim\beta_i n$), which is what KINSOL's `fscale` wants; (iii) the equilibrium is
$d_i=\beta_i n/\lambda_i=O(10^{-3})n$ instead of $O(10^{2\text{–}3})n$.

**Equilibria.** Critical, $q=0$, $\rho=0$: $d_i=\beta_i n/\lambda_i$ for any $n$. Subcritical with source ($\rho<0$,
$q>0$): $n_\infty=-\Lambda q/\rho$ with $d_i=\beta_in_\infty/\lambda_i$ (insert into (1.2): $\rho n+\Lambda q=0$).

With $y=(n,d)$ and constant $\rho$, (1.2) reads $\dot y=Ay+(q,0)^{\top}$,

$$
A(\rho)=\begin{pmatrix}(\rho-\beta)/\Lambda & \lambda_1/\Lambda\ \cdots\ \lambda_G/\Lambda\\ \beta_1 & -\lambda_1\\ \vdots & &\ddots\\ \beta_G & & &-\lambda_G\end{pmatrix}.
\tag{1.3}
$$

$A$ is an irreducible **Metzler** matrix (off-diagonal entries $\ge0$, and $A_{0i}A_{i0}>0$). This is the structural
fact behind positivity of the exact flow (§5.6).

### 1.2 Inhour equation and spectrum

**Proposition 1.1 (inhour; proved).** Let $\beta_i>0$ and $0<\lambda_1<\dots<\lambda_G$. The eigenvalues $\omega$ of $A(\rho)$ are exactly the roots of

$$
\rho=\Lambda\omega+\sum_{i=1}^{G}\frac{\beta_i\,\omega}{\omega+\lambda_i}, \tag{1.4}
$$

all real and simple: one root in each of $(-\lambda_1,\infty)$, $(-\lambda_{i+1},-\lambda_i)$ ($i<G$), and $(-\infty,-\lambda_G)$.
The largest root $\omega_0$ has the sign of $\rho$. For $\rho<\beta$ the lowest ("prompt") root satisfies $\omega_G\approx-(\beta-\rho)/\Lambda$
to leading order in $\Lambda$.

*Proof.* Let $T=\mathrm{diag}(1,t_1,\dots,t_G)$ with $t_i^2=\Lambda\beta_i/\lambda_i$. Then $T^{-1}AT$ is symmetric (its $(0,i)$ and $(i,0)$ entries both equal
$\sqrt{\lambda_i\beta_i/\Lambda}$), hence has real eigenvalues. It is an arrowhead matrix; $\det(A-\omega I)=0$ is
$\frac{\rho-\beta}{\Lambda}-\omega+\sum_i\frac{\lambda_i\beta_i/\Lambda}{\omega+\lambda_i}=0$, which after multiplication by $\Lambda$ is (1.4) since
$\beta_i-\lambda_i\beta_i/(\omega+\lambda_i)=\beta_i\omega/(\omega+\lambda_i)$. The function $g(\omega)=\Lambda\omega+\sum\beta_i\omega/(\omega+\lambda_i)-\rho$ has
$g'=\Lambda+\sum\beta_i\lambda_i/(\omega+\lambda_i)^2>0$ and tends to $-\infty/+\infty$ at the ends of each interval between poles, which gives exactly one simple
root per interval. $g(0)=-\rho$ and $g$ increasing on $(-\lambda_1,\infty)$ give $\mathrm{sign}\,\omega_0=\mathrm{sign}\,\rho$. The prompt-root statement follows from
$\sum\beta_i\omega/(\omega+\lambda_i)\to\beta$ for $|\omega|\gg\lambda_G$. $\square$

*Check:* `t4_pke_dg.py` verifies (1.4) on the eigenvalues of (1.3) to $10^{-15}$.

**Stiffness.** With illustrative values $\Lambda=2\cdot10^{-5}$ s, $\beta\approx0.0065$, the prompt root is
$\approx-325\ \mathrm{s}^{-1}$ at $\rho=0$ and $-(\beta-\rho)/\Lambda$ in general; the slowest precursor mode is
$\sim-\lambda_1=-0.0124\ \mathrm{s}^{-1}$; with xenon ($\lambda_{\rm Xe}\sim2\cdot10^{-5}\,\mathrm{s}^{-1}$) the spread is
$\gtrsim10^{7}$–$10^{8}$. An explicit method needs $h<2/|\omega_G|\sim$ ms; the slabs of the PDE part are
seconds to hours after the initial transient. Hence L-stability (§5.3) is a requirement, not a luxury.

### 1.3 Amplitude, power, flux, energy bookkeeping

**Definition.** Let $F_0$ [fissions/s] be the nominal fission rate; the fission rate is $F(t)=F_0\,n(t)$ ($n$ is the
normalised fission rate, equivalently the one-group flux amplitude). Let $\phi(t)=\phi_0 n(t)$ be the
volume-averaged one-group flux with $F_0=\Sigma_f V\phi_0$, so $\phi_0=F_0/(\Sigma_fV)$ [cm$^{-2}$s$^{-1}$]. For poison
equations only the *products* $\sigma\phi_0$ appear, so $\phi_0$ must be consistent with the one-group
$\sigma$ (spectrum-averaged cross sections) used.

**Energy partition (Definition).** Let $E_{\rm rec}$ [J/fission] be the total energy recovered per fission in the
convention of the decay-heat data set, $\alpha_j$ [W per (fission/s)] and $\lambda_j$ the decay-heat exponential terms
(§3), $r_c$ the actinide capture rate per fission and $e_U,e_{Np}$ the decay energies (§3.3). The power deposited promptly at $n=1$ is

$$
P_{\rm fis,0}:=F_0\Big(E_{\rm rec}-\sum_j\frac{\alpha_j}{\lambda_j}-r_c\,(e_U+e_{Np})\Big),\qquad
P(t)=P_{\rm fis,0}\,n(t)+P_{\rm dh}(t). \tag{1.5}
$$

so that the energy released per fission, integrated over all time, is $E_{\rm rec}$ by construction. The data file must declare which convention its $E_{\rm rec}$ follows (whether it already contains the
delayed fission-product and actinide energies); the code rejects $P_{\rm fis,0}<0$. Rated power is
$P_0=P_{\rm fis,0}+P_{\rm dh,0}$, with $P_{\rm dh,0}$ the decay heat at the initial irradiation state.

**Remark (units checked).** $\alpha_j$ [W/fission] $\times$ $F$ [fission/s] $=$ W. $h_j:=H_j/P_0$ is dimensionless and obeys
$\dot h_j=a_j n-\lambda_j h_j$ with $a_j=\alpha_j F_0/P_0=\alpha_j/E_{\rm rec}$ [1/s] (when $P_0=F_0E_{\rm rec}$).

---

## 2. Reactivity and feedback

### 2.1 Decomposition

$$
\rho(t)=\rho_{\rm ext}(t)+\sum_{r}\mathcal R_r\big(z_r(t)\big)-w_X\,\chi(t)-w_S\,\varsigma(t), \tag{2.1}
$$

* $\rho_{\rm ext}$: control-rod/scram/boron-programme contribution, a prescribed function of time (or of a control state);
  at $t=0$ it contains the **criticality offset**: the code sets $\rho_{\rm ext}(0)$ such that $\rho(0)=0$ for the initial
  (steady) state, or $\rho(0)=-\Lambda q/n_0$ for a subcritical initial state with source.
* $z_r$: reactivity-relevant **observables**, volume/importance-weighted averages of fluid and solid unknowns,

  $$
  z_r(t)=\sum_{e}\mathbf w_{r,e}^{\top}\,\zeta_r\big(U_e(t)\big), \tag{2.2}
  $$

  with $\mathbf w_{r,e}\ge0$ user-supplied (typically flux$^2$/importance weights, $\sum\mathbf w=1$) and $U_e$ the
  spatial unknowns of element $e$ (core fuel nodes, core fluid cells).
  Standard choices: $z_{\rm D}$ = weighted fuel temperature (Doppler), $z_\rho$ = weighted mixture density
  $\sum_k\alpha_k\rho_k$ (a *linear* functional of the conserved variables), $z_T$ = weighted liquid temperature,
  $z_B$ = weighted boron concentration (passive scalar) ;
* $\mathcal R_r$: smooth scalar functions (user-supplied, with exact derivative), e.g. $\mathcal R_{\rm D}=a_D\ln(z_D/z_{D,0})$ or
  $a_D(\sqrt{z_D}-\sqrt{z_{D,0}})$, $\mathcal R_\rho,\mathcal R_T$ tables or polynomials, $\mathcal R_B=-a_B(z_B-z_{B,0})$.
  Void/density feedback arises through $z_\rho$ and needs no extra model in the n-phase formulation.
* $-w_X\chi-w_S\varsigma$: poison reactivities (§4); $w_X,w_S\ge0$ are worth multipliers (default 1) that correct the one-group
  infinite-medium relation for spatial effects; they are calibrated to design data, not derived.

The decomposition is additive (first order); cross terms are to be absorbed in the tables $\mathcal R_r$.

### 2.2 Heat source into fluid and heat structures

The volumetric heat source in solid $s$ is

$$
\dot q_{s}'''(x,t)=\frac{\eta_{s}^{\rm fis}\,P_{\rm fis,0}\,n(t)\,\psi_{\rm f}(x)+\eta_s^{\rm dh}\,P_0\sum_j h_j(t)\,\psi_{\rm dh}(x)}{V_s}, \tag{2.3}
$$

with axial/radial shapes $\psi_{\rm f},\psi_{\rm dh}$ (normalised to 1) and direct-heating fractions $\eta$ (user data; $\sum_s\eta_s=1$,
including a direct coolant fraction). $\eta$ and $\psi$ are inputs; they are **not** state dependent.

### 2.3 Why this coupling matters for the solver

(2.1)–(2.3) make the kinetics block an *arrowhead* appendix to the PDE Jacobian: a dense row (the $n$-row depends on all
weighted core unknowns through $z_r$) and a dense column (all heat-structure rows depend on $n$ and $h_j$). Both are low
rank (§6.5).

---

## 3. Decay heat

### 3.1 ANS-5.1 summation structure (description only)

ANSI/ANS-5.1-2014 *Decay Heat Power in Light Water Reactors* gives, for each fissioning nuclide $k$ (the major
ones: U-235, Pu-239, U-238, Pu-241 — [to verify the exact list for the 2014 edition]), the fission-product decay power after a *fission pulse* as a finite sum of
exponentials, with best-estimate coefficients and uncertainty information (the number of terms per nuclide is fixed by
the standard — [to verify the number for the 2014 edition]):

$$
f_k(t)=\sum_{j=1}^{J}\alpha_{kj}\,e^{-\lambda_{kj}t}\qquad[\text{W per fission}]. \tag{3.1}
$$

For an irradiation history with fission rate $F_k(t')=\phi_k(t')F(t')$ ($\phi_k$ = fraction of fissions in nuclide $k$) the
fission-product power is the convolution $\sum_k\int_{-\infty}^{t}F_k(t')f_k(t-t')\,dt'$. The standard additionally has
(i) an **actinide term** from U-239 and Np-239 (a two-step chain fed by neutron capture in U-238), and (ii) a
**capture correction** factor $G$ accounting for neutron capture in fission products (dependent on irradiation history and flux level).
The standard also provides uncertainty estimates, used in licensing as best-estimate plus a multiple of the standard
deviation. *None of the numbers are given here; they are in a copyrighted standard.*

**Proposition 3.1 (convolution = ODEs; proved).** Define $H_{kj}(t)=\int_{-\infty}^{t}F_k(t')\alpha_{kj}e^{-\lambda_{kj}(t-t')}dt'$. Then
$\dot H_{kj}=\alpha_{kj}F_k-\lambda_{kj}H_{kj}$ and $P_{\rm FP}=\sum_{kj}H_{kj}$. If $F_k\ge0$ and $\alpha_{kj}\ge0$ then
$H_{kj}\ge0$ for all $t$ (exact flow). Energy: $\int_0^\infty f_k=\sum_j\alpha_{kj}/\lambda_{kj}$ is the delayed energy per fission.

*Proof.* Differentiate under the integral (Leibniz rule): $\dot H=\alpha F-\lambda H$; positivity from the variation-of-constants formula. $\square$

In dimensionless form each group is a "precursor-like" equation, $\dot h_{kj}=a_{kj}\,n-\lambda_{kj}h_{kj}$,
$a_{kj}=\phi_k\alpha_{kj}F_0/P_0$, $P_{\rm dh}=P_0\sum h_{kj}\,G(t)+P_{\rm act}$, i.e. a lower-triangular linear system
with Metzler structure. It is **linear in the state, linear in $n$**, hence adds only constant entries to the Jacobian
(§6). The group decay constants span $\sim10^{-9}$–$10^{1}\,\mathrm{s}^{-1}$ ("stiff in the resolvable sense": L-stability
again removes any step-size restriction, §5.3). The fission fractions $\phi_k$ vary slowly with burn-up and are treated as
given piecewise-constant data (hence no state dependence).

**Uncertainty option.** A multiplier $m\ge0$ (number of standard deviations) is applied as
$\alpha_{kj}\to\alpha_{kj}+m\,\alpha^{\sigma}_{kj}$, where $\alpha^{\sigma}$ is a second exponential-sum fit of the
uncertainty curve supplied in the data file (zero if absent). I do not assume that the standard publishes
group-wise uncertainties; the interface only requires that the **1-sigma curve be representable as an exponential sum with
non-negative coefficients**, which keeps positivity (§5.6) and linearity.

### 3.2 Decay-heat data interface (proposal)

The coefficients must not be hard-coded unless public: ANS-5.1 tables are licensed. The repository ships only a *loader
and validator* plus a synthetic file clearly marked as not ANS-5.1 data. Because the project's C++ is standard-library
only, the format is line-oriented (no JSON dependency):

```
# decay-heat data set; '#' starts a comment; keys are case-sensitive; one record per line
format_version   1
title            <free text>
source           <e.g. "licensed copy of ANSI/ANS-5.1-2014, Table x" or "fit to DCD curve y" or "synthetic">
placeholder      yes|no            # production runs refuse "yes" unless --allow-placeholder
energy_rec_J     <E_rec>           # J per fission, convention stated by:
energy_convention total|prompt_only
nuclide          U235 | PU239 | U238 | PU241 | <name>
group            <nuclide> <alpha_W_per_fission> <lambda_per_s> [<alpha_sigma>]   # repeated J times per nuclide
actinide         capture_per_fission <r_c>  U239 <e_J> <lambda> NP239 <e_J> <lambda>   # optional
capture_correction  table  <t_cool_s> <G> ...   # optional; or   none
checksum         <hex>              # optional integrity check of the numeric records
```

Validation rules enforced at load time: all $\lambda_{kj}>0$ and distinct within a nuclide; all $\alpha_{kj}\ge0$ and
$\alpha^\sigma_{kj}\ge0$ (positivity, §5.6; a fit violating this is rejected with a message, not silently clipped);
$\sum_j\alpha_{kj}/\lambda_{kj}<E_{\rm rec}$ (energy partition (1.5) gives $P_{\rm fis,0}\ge0$); $G>0$.

**DCD-matching option (D9).** For a tabulated curve $P_{\rm dh}(t)/P_0$ after (effectively) infinite irradiation,
the pulse response is $g(s)=-\frac{d}{ds}[P_{\rm dh}/P_0](s)$ and $P_{\rm dh}/P_0=\sum_j c_je^{-\lambda_jt}$ with
$c_j=a_j/\lambda_j$. An *offline* tool fits $c_j\ge0$ on a fixed log-spaced $\lambda$ grid by non-negative least squares with
relative weighting; the output is a data file as above (`source fit ...`). `t4_poisons_decayheat.py` demonstrates the
procedure with an **illustrative** public power-law pulse response $g(s)=0.0622\cdot0.2\,s^{-1.2}$ (of Way–Wigner type; the form
is from memory — [to verify]; it is used only to exercise the fit): with 31 grid values per 10 decades, 30 active
groups reproduce it to $7\cdot10^{-5}$ relative on $1\ \mathrm{s}\le t\le10^8$ s. Non-negativity of the fit is what
guarantees $a_j\ge0$ and therefore positivity of the exact flow.

### 3.3 Actinide chain structure

Neutron capture in U-238 produces U-239, which decays to Np-239, which decays to Pu-239. With $r_c$ captures per fission,
the two decay powers $H_U=e_U\lambda_UN_U$ and $H_{Np}=e_{Np}\lambda_{Np}N_{Np}$ satisfy

$$
\dot H_U=e_U\lambda_U r_c\,F-\lambda_UH_U,\qquad
\dot H_{Np}=\lambda_{Np}\frac{e_{Np}}{e_U}\,H_U-\lambda_{Np}H_{Np}, \tag{3.2}
$$

(a Metzler chain). The decay energies $e_U,e_{Np}$ and $r_c$ come from the data file; half-lives (about 23.5 min and
2.355 d) are public nuclear data to be taken from an evaluated library ([to verify]); `t4_poisons_decayheat.py` uses them
as illustrative values and checks the discretisation of the chain against its closed-form (Bateman) solution.

### 3.4 Capture correction

$G$ is a positive scalar function of cooling time and irradiation history, supplied as a table. In the residual it is a
*known* function of $t$ (a clock state, or of the history scalars fixed at the start of a run), evaluated at the time
nodes, so it does not contribute to the Jacobian. (If $G$ is later made to depend on the flux level, it would add the column
$\partial G/\partial n$.)

### 3.5 Initial state from an irradiation history

For piecewise-constant history $n=n_\ell$ on $[\tau_\ell,\tau_{\ell+1}]$ before $t=0$, the initial group states are
$h_j(0)=\sum_\ell \frac{a_jn_\ell}{\lambda_j}\big(e^{-\lambda_j(0-\tau_{\ell+1})}-e^{-\lambda_j(0-\tau_\ell)}\big)$
(variation of constants); for infinite irradiation $h_j(0)=a_jn/\lambda_j$.

---

## 4. Poisoning: I-135/Xe-135 and Pm-149/Sm-149

### 4.1 Equations in physical units

With atom densities $I,X$ [cm$^{-3}$], yields $\gamma_I,\gamma_X$ per fission, $\sigma_X$ [cm$^2$], flux $\phi=\phi_0n$ and
fission-rate density $\Sigma_f\phi$:

$$
\dot I=\gamma_I\Sigma_f\phi-\lambda_II,\qquad
\dot X=\gamma_X\Sigma_f\phi+\lambda_II-(\lambda_X+\sigma_X\phi)X, \tag{4.1}
$$

and for Pm-149 ($P$) and Sm-149 ($S$, stable, no direct yield):

$$
\dot P=\gamma_P\Sigma_f\phi-\lambda_PP,\qquad \dot S=\lambda_PP-\sigma_S\phi S. \tag{4.2}
$$

### 4.2 Reactivity-normalised form (recommended code variables)

For a one-group, infinite-medium relation $k=\nu\Sigma_f/(\Sigma_a+\Sigma_X)$ the poison contributes exactly
$\Delta\rho=-\Sigma_X/(\nu\Sigma_f)$ to $\rho=1-1/k$ (proof: $\rho=1-(\Sigma_a+\Sigma_X)/(\nu\Sigma_f)$). Put

$$
\iota=\frac{\sigma_X I}{\nu\Sigma_f},\quad \chi=\frac{\sigma_X X}{\nu\Sigma_f},\quad
\pi=\frac{\sigma_S P}{\nu\Sigma_f},\quad \varsigma=\frac{\sigma_S S}{\nu\Sigma_f},\qquad
\Phi_X=\sigma_X\phi_0,\ \ \Phi_S=\sigma_S\phi_0\ [\mathrm{s}^{-1}],
$$

with $\nu\Sigma_f$ held constant (burn-up slow). Then (4.1)–(4.2) become, with **no geometry or number densities**,

$$
\begin{aligned}
\dot\iota&=\tfrac{\gamma_I}{\nu}\Phi_X\,n-\lambda_I\iota,\\
\dot\chi&=\tfrac{\gamma_X}{\nu}\Phi_X\,n+\lambda_I\iota-(\lambda_X+\Phi_X n)\chi,\\
\dot\pi&=\tfrac{\gamma_P}{\nu}\Phi_S\,n-\lambda_P\pi,\\
\dot\varsigma&=\lambda_P\pi-\Phi_S\,n\,\varsigma ,
\end{aligned}\qquad \rho_X=-w_X\chi,\ \rho_S=-w_S\varsigma. \tag{4.3}
$$

The state is bounded and of order $10^{-2}$ ($\chi_{\rm eq}\sim2\%$). The only nonlinearity is the bilinear burn-up term
$\Phi_Xn\chi$ (and $\Phi_Sn\varsigma$). **Caveats:** the one-group normalisation and the constancy of $\nu\Sigma_f$ are modelling
assumptions; $w_X,w_S$ (§2.1) absorb the spatial/spectral error; the code should expose them. Xenon spatial oscillations are
outside a point model.

### 4.3 Closed forms

**Proposition 4.1 (proved).** For constant $n=1$:

1. equilibrium $\iota_{\rm eq}=\frac{\gamma_I}{\nu}\frac{\Phi_X}{\lambda_I}$, $\ \chi_{\rm eq}=\frac{\gamma_I+\gamma_X}{\nu}\frac{\Phi_X}{\lambda_X+\Phi_X}$, hence
   $\rho_X^{\rm eq}\to-w_X(\gamma_I+\gamma_X)/\nu$ as $\Phi_X\to\infty$ (saturation);
2. $\varsigma_{\rm eq}=\gamma_P/\nu$, **independent of the flux**;
3. after shutdown ($n=0$ for $t\ge0$ from the equilibrium state $(\iota_0,\chi_0)$):
   $\iota=\iota_0e^{-\lambda_It}$, $\ \chi(t)=\chi_0e^{-\lambda_Xt}+\frac{\lambda_I\iota_0}{\lambda_I-\lambda_X}\big(e^{-\lambda_Xt}-e^{-\lambda_It}\big)$,
   $\ \varsigma(t)=\varsigma_0+\pi_0(1-e^{-\lambda_Pt})$, so $\varsigma_\infty=\varsigma_0+\pi_0=\frac{\gamma_P}{\nu}\big(1+\Phi_S/\lambda_P\big)$;
4. $\chi$ has an interior maximum iff $\dot\chi(0^+)>0$, i.e. iff $\gamma_I\Phi_X>\lambda_X\gamma_X$, at
   $t^*=\ln\!\big[\frac{\lambda_IC}{\lambda_X(C-\chi_0)}\big]/(\lambda_I-\lambda_X)$ with $C=\lambda_I\iota_0/(\lambda_X-\lambda_I)$.

*Proof.* (1),(2): set the right-hand sides to zero. (3): solve the linear ODEs by variation of constants. (4): $\dot\chi=0$ in (3)
gives $e^{(\lambda_I-\lambda_X)t}=\lambda_IC/(\lambda_X(C-\chi_0))$; at $t=0$,
$\dot\chi(0^+)=\lambda_I\iota_0-\lambda_X\chi_0$, and inserting (1) gives the stated criterion. $\square$

*Check (illustrative data):* `t4_poisons_decayheat.py` — with $\Phi_X=7.8\cdot10^{-5}\,\mathrm{s}^{-1}$ (about $3\cdot10^{13}$ n cm$^{-2}$s$^{-1}$ and $\sigma_X\approx2.6\cdot10^{6}$ b, textbook-level numbers, [to verify])
the equilibrium worth is $-2147$ pcm against a saturation of $-2727$ pcm, the post-shutdown peak is $1.88\chi_0$ at
$t^*=8.34$ h; numeric maximum on a fine grid agrees to 2 s.

### 4.4 Positivity of the poison variables

The right-hand sides are Metzler in $(\iota,\chi,\pi,\varsigma)$ when $n\ge0$ (off-diagonal coupling $\lambda_I,\lambda_P\ge0$,
sources $\ge0$); the exact flow therefore keeps them $\ge0$. For DG(N) see §5.6: violation requires $\lambda h$ of order 3 or larger;
with $\lambda_I\approx3\cdot10^{-5}\,\mathrm{s}^{-1}$ that means slabs of $\gtrsim10^{5}$ s, which the slab controller should not use
in an active-poison transient.

---

## 5. Upwind time-DG for this system

### 5.1 The discrete problem

On each slab solve (0.1) for $u\in\mathbb P_N^m$ with $F$ from (1.2), (3.1), (4.3), and $\rho$ from (2.1)–(2.2). Three quadrature
realisations of $\int F(t,u)\cdot v$ are distinguished, because the accuracy analysis (§5.4) turns on them:

* **R (right-Radau):** $N+1$ right-Radau nodes $c_i$ ($c_{N+1}=1$) and weights $w_i$ (exact for degree $\le2N$); test functions = Lagrange polynomials on the $c_i$;
  $F$ evaluated pointwise at $c_i$.
* **G (Gauss):** $M$-point Gauss–Legendre quadrature of $F(t,u(t))v$ with $u$ evaluated from its polynomial.
* **C (CGL-interpolated):** $F(t,u)$ evaluated at the $N+1$ CGL nodes, interpolated in $\mathbb P_N$ and integrated exactly
  (this is the "collocated nonlinearity" of the T1 design).

### 5.2 Amplification factor: equivalence with the subdiagonal Padé approximant

For $\dot y=\mathsf z\,y$ ($\mathsf z=\lambda h$ complex) with $y_n=1$, $u(1)=R_N(\mathsf z)$ is the stability function of DG(N).

**Lemma 5.1 (unisolvence; proved).** The bilinear form $a(u,v)=\int_0^1u'v\,ds+u(0)v(0)$ on $\mathbb P_N\times\mathbb P_N$ is nondegenerate:
$a(u,v)=0\ \forall v$ implies $u=0$.
*Proof.* $v=u$: $a(u,u)=\frac12(u(1)^2+u(0)^2)=0$, so $u(0)=0$. $v=u'\in\mathbb P_{N-1}$: $a(u,u')=\|u'\|^2=0$, so $u$ is constant, $=0$. $\square$

**Proposition 5.2 (DG(N) = subdiagonal Padé; proved here).** $R_N=P_N/Q_{N+1}$ is the $(N,N+1)$ Padé approximant of $e^{\mathsf z}$,

$$
P_N(\mathsf z)=\sum_{i=0}^{N}\frac{(2N+1-i)!\,N!}{(2N+1)!\,i!\,(N-i)!}\mathsf z^i,\qquad Q_{N+1}(\mathsf z)=\sum_{i=0}^{N+1}\frac{(2N+1-i)!\,(N+1)!}{(2N+1)!\,i!\,(N+1-i)!}(-\mathsf z)^i,
$$

and $R_N(\mathsf z)-e^{\mathsf z}=(-1)^{N}\frac{N!\,(N+1)!}{(2N+1)!\,(2N+2)!}\,\mathsf z^{2N+2}+O(\mathsf z^{2N+3})$. In particular the slab-end order is $2N+1$.

*Proof.* (a) *Degrees.* In any basis the DG equations are $(\mathsf A-\mathsf z\mathsf B)c=b\,y_n$, with constant $\mathsf A$ (from $a(\cdot,\cdot)$), $\mathsf B$ (mass matrix) and the vector $b$ from $v(0)$.
$\mathsf A$ is invertible by Lemma 5.1, so $R=\ell^\top(\mathsf A-\mathsf z\mathsf B)^{-1}b=\ell^\top\mathrm{adj}(\cdot)b/\det(\cdot)$ has numerator degree $\le N$ and denominator degree $\le N+1$ in $\mathsf z$, $Q(0)\ne0$.

(b) *Local expansion.* $u(\cdot;\mathsf z)=\sum_k u_k(s)\mathsf z^k$ is analytic near $\mathsf z=0$ with $a(u_0,v)=v(0)$, $a(u_k,v)=(u_{k-1},v)_{L^2}$. The polynomials $s^k/k!$ satisfy exactly these recursions and belong to $\mathbb P_N$ for $k\le N$,
so by Lemma 5.1 $u_k=s^k/k!$ ($k\le N$). Hence $e:=e^{\mathsf zs}-u=O(\mathsf z^{N+1})$ uniformly on $[0,1]$.

(c) *Duality.* Subtracting the DG equation from the exact one gives $\int_0^1(e'-\mathsf ze)v+e(0)v(0)=0$ for $v\in\mathbb P_N$, where $e'-\mathsf ze=-r$, $r:=u'-\mathsf zu\in\mathbb P_N$.
Take $\psi(s)=e^{-\mathsf zs}$, so $\psi'+\mathsf z\psi=0$; integration by parts gives $\int(e'-\mathsf ze)\psi+e(0)\psi(0)=e(1)\psi(1)$. With $v=\Pi\psi$ ($L^2$ projection onto $\mathbb P_N$; $\int r(\psi-\Pi\psi)=0$) we obtain the exact identity

$$
e(1)\,\psi(1)=e(0)\,\big(\psi(0)-(\Pi\psi)(0)\big).
$$

Since $\psi=\sum(-\mathsf zs)^k/k!$ and $\Pi$ reproduces $\mathbb P_N$, $\psi-\Pi\psi=O(\mathsf z^{N+1})$; with (b), $e(1)=e^{\mathsf z}-R_N(\mathsf z)=O(\mathsf z^{2N+2})$.

(d) *Uniqueness.* If $P/Q$ and $P'/Q'$ both have types $(N,N+1)$ and agree with $e^{\mathsf z}$ up to $O(\mathsf z^{2N+2})$, then $PQ'-P'Q$ has degree $\le2N+1$ and is $O(\mathsf z^{2N+2})$, hence zero. So $R_N$ is *the* Padé approximant. The closed forms are the classical coefficients of Padé approximants to the exponential (Hairer–Wanner II, Ch. IV — [to verify the numbering]); they were verified symbolically against the DG matrix solve for $N\le6$ (error constants included). $\square$

*Check:* `t4_dg_amplification.py` solves the DG(N) system symbolically (Chebyshev trial, exact integration) and compares with $P_N/Q_{N+1}$, $N=0..6$; checks the error constants.

### 5.3 A-/L-stability, stiffness, stage order

**Proposition 5.3 (cited + verified).** $R_N$ is A-stable for all $N\ge0$ (Ehle's conjecture on subdiagonal Padé approximants of $e^{\mathsf z}$, proved with order-star theory; Hairer–Wanner II, Ch. IV — [to verify the exact statement/section]). It is L-stable, because $\deg P_N<\deg Q_{N+1}$; in fact (proved from the leading coefficients above)

$$
\lim_{|\mathsf z|\to\infty}\mathsf z\,R_N(\mathsf z)=(-1)^{N+1}(N+1). \tag{5.1}
$$

Verified here: for $N\le10$ the E-polynomial $Q(i y)Q(-i y)-P(iy)P(-iy)$ has non-negative coefficients (so $|R_N(iy)|\le1$) and all poles lie in $\mathrm{Re}\,\mathsf z>0$.

**Remark (algebraic, not exponential, damping).** By (5.1) a stiff component of amplitude $a$ leaves a slab-end residue $\approx(N+1)a/|\mathsf z|$,
not $e^{-|\mathsf z|}$. For the prompt mode of (1.2), $\mathsf z=-h(\beta-\rho)/\Lambda$ and $a=n^+-n^-$ (the prompt jump), this gives the leading error
$\;\delta n/n\approx(N+1)\Lambda\,(n^+-n^-)/\big(h(\beta-\rho)\,n\big)$. Check: $N=2$, $\Lambda=10^{-11}$ s, $h=1$ ms, $\rho=\beta/2$:
measured $4.614\cdot10^{-6}$, predicted $4.612\cdot10^{-6}$ (`t4_pke_dg.py`).

**Remark (singular step sizes, growing modes).** $Q_{N+1}$ has no zero in $\mathrm{Re}\,\mathsf z\le0$, but for even $N$ it has a
positive real zero, so the *linearised slab matrix is singular at $h\,\omega_0=p_N$* for a growth rate $\omega_0>0$:

| $N$ | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---|---|---|---|---|---|---|---|
| real pole $p_N$ of $R_N$ | 1 | none | 3.6378 | none | 6.2867 | none | 8.9368 | none |

(computed in `t4_dg_amplification.py`; the Jacobian condition number jumps by $\ge10^{3}$ at these values, `t4_pke_dg.py`, e.g. $\rho=300$ pcm gives $\omega_0=0.141\,\mathrm{s}^{-1}$ and
singular slabs at $h=7.1$ s ($N=0$), $25.7$ s ($N=2$)). The slab controller must keep $h\omega_0$ away from $p_N$ (a safe rule: $h\omega_0\le p_N/2$ for even $N$, or use odd $N$).
In the nonlinear problem this applies to the Jacobian at the current iterate. This is a consequence of A-stability being weaker than "stable
for all $\mathrm{Re}\,\mathsf z>0$ with bounded amplification".

**Remark (stage order).** DG(N) with right-Radau quadrature is Radau IIA with $N+1$ stages (Prop. 5.4), which has stage order $N+1$ (Hairer–Wanner II). Error in the
intermediate stage values (hence in $u(t)$ inside the slab) is $O(h^{N+1})$ for the *stiff*-component response; see §5.4 for the measured consequence.

### 5.4 Accuracy: order $2N+1$ at slab ends and what breaks it

**Proposition 5.4 (cited; identity verified).** DG(N) with the $(N+1)$-point right-Radau quadrature (variant R) is algebraically the $(N+1)$-stage Radau IIA Runge–Kutta method: the stage values are $U_i=u(c_i)$ and $y_{n+1}=u(1)$
(Lesaint & Raviart 1974; Hairer & Wanner II, Radau IIA, order $2N+1$ for general nonlinear $f$, stage order $N+1$).
*Sketch of the equivalence:* with $\omega(s)=\prod(s-c_i)$ and $J=u(0^+)-u^-$, the polynomial $p=u-J\,\omega/\omega(0)\in\mathbb P_{N+1}$ satisfies
$p(0)=u^-$, $p(c_i)=u(c_i)$, and $p'(c_i)=f(p(c_i))$ iff $w_ic_i\,\omega'(c_i)^2=\omega(0)^2$; $p(1)=u(1)$. I verified this identity to $10^{-25}$ for $N\le8$
(`t4_dg_amplification.py`); a general proof is the content of the cited equivalence.
For linear constant-coefficient problems the equivalence also holds with exact integration (the integrand has degree $2N$).

**Numerical findings (not proved), `t4_pke_dg.py`.** Slab-end error of $n$ vs. an accurate Radau reference (rtol $10^{-13}$), refined-$h$ windows above noise:

| problem | R (Radau) | G (Gauss, $M=N+1$) | C (CGL-interpolated) |
|---|---|---|---|
| step reactivity (linear), $N=1,2,3$ | 2.96, 5.04, 7.05 | same (exact) | same (exact) |
| ramp reactivity, $N=1,2,3$ | — | 2.94, 4.92, 6.48 | — |
| nonlinear feedback (non-stiff), $N=1,2,3$ | 2.95, 4.95, 6.70 | 2.97, 4.95, 6.65 | **1.97, 3.97, 3.95** ($N=4,5$: 5.75, 5.80) |
| stiff regime $\Lambda=10^{-9}$ s, ramp, $n$ (slaved variable) | **2.98, 4.66, 5.94** | **2.00, 3.00, 3.97** | 2.00, 2.4$^\dagger$, 4.01 |

($^\dagger$ last window before round-off; the preceding pairs give 3.8–3.96. The expected value for R is $2N+1$; asymptotic windows for large $N$ are short because the error reaches round-off, hence 6.70 vs 7.)

* **Linear constant-coefficient problems** — all variants coincide with Radau IIA and give $2N+1$ (this is Prop. 5.2/5.4).
* **Collocated nonlinearities (variant C) lose the superconvergence.** The observed order is $2\lfloor N/2\rfloor+2$ for
  $N=1..5$, i.e. $N+1$ for odd $N$ and $N+2$ for even $N$.
  **Conjecture 5.5:** this holds for all $N\ge1$ for any nonlinearity whose interpolation error against $\mathbb P_N$ is not annihilated by the test space (explanation sketch: interpolation at $N+1$ CGL points
  followed by exact $L^2$ integration against $\mathbb P_N$ leaves an $O(h^{N+1})$ consistency error whose projection onto the adjoint solution is not higher order; the even/odd pattern is that of Lobatto-node exactness). It is the "aliasing" of T1 §5 in the time direction.
* **Gauss-point enforcement of the stiff algebraic row.** For $\Lambda\to0$ the $n$-row is algebraic. Variant G enforces it as an $L^2$ projection
  onto $\mathbb P_N$ (or at interior Gauss points) and the slab-end value of $n$ — which is *extrapolated*, not a node — converges only with order $N+1$,
  whereas variant R enforces it at $c_{N+1}=1$ and keeps $2N+1$ (errors are 2–3 decades smaller at equal $h$; the slow variable $d_i$ keeps $2N+1$ in all variants). This is the Radau IIA index-1 property.

**Recommendation to L2b (binding unless T1 shows otherwise).** Evaluate the kinetics/poison/decay-heat block with the **right-Radau** rule (variant R), with the unknowns kept in the Chebyshev/CGL representation of
the slab: the residual rows are the $N+1$ lumped equations $w_i\,[E\,u'(c_i)-hF(t_i,u(c_i))]+\ell_i(0)E\,(u(0^+)-u^-)$, where $u'(c_i)$, $u(c_i)$ and $u(0^+)$ are linear maps of the
CGL values (small dense $(N+1)\times(N+1)$ matrices computed once). This is Radau IIA, keeps $2N+1$ at slab ends for the nonlinear feedback system and for the stiff prompt limit, and costs nothing since the block is tiny.
If the project instead keeps variant C for uniformity, the kinetics accuracy is capped at $2\lfloor N/2\rfloor+2$ (still adequate when the fluid part, itself collocated, is the limiting factor; see T1 §6).

### 5.5 Prompt-jump limit $\Lambda\to0$

For $\Lambda=0$, (1.2) is an index-1 DAE: $0=(\rho-\beta)n+\sum\lambda_id_i$ with $\dot d_i=\beta_in-\lambda_id_i$ (for $\rho<\beta$,
$n=\sum\lambda_id_i/(\beta-\rho)$, and the reduced system $\dot d=Bd$ with $B=-\mathrm{diag}(\lambda)+\beta\lambda^{\top}/(\beta-\rho)$).

**Proposition 5.6 (prompt jump; proved).** Let $y(0^-)=(n^-,d^-)$ with $d_i^-=\beta_in^-/\lambda_i$ and $q=0$, and let $\rho$ jump to $\rho_+<\beta$ at $t=0$. For $\Lambda\to0$ the solution
satisfies $n(0^+)=n^-\beta/(\beta-\rho_+)$ (and $d$ is continuous).
*Proof.* Insert $d(0^+)=d^-$ into the algebraic relation: $(\beta-\rho_+)n(0^+)=\sum\lambda_id^-_i=\beta n^-$. $\square$

**Proposition 5.7 (consistency of DG(N) with the DAE limit; proved).** Write the slab system for (1.2) with constant $\rho$ as $\mathcal M(\Lambda)\,\mathbf Y=\mathbf b$, where $\mathcal M$ is affine in $\Lambda$ (only the $n$-rows contain $\Lambda$, multiplying $\mathsf D=\mathsf A_N+\ell(0)\ell(0)^\top$ which is invertible by Lemma 5.1).
If $\rho\ne\beta$ and $h\,\omega^{(0)}_k$ is not a zero of $Q_{N+1}$ for every eigenvalue $\omega_k^{(0)}$ of $B$, then $\mathcal M(0)$ is invertible; the DG(N) solution of (1.2) is analytic in $\Lambda$ near $0$ and
$\ u_{\rm DG}(\Lambda)=u_{\rm DG}(0)+O(\Lambda)$, where $u_{\rm DG}(0)$ is the DG(N) solution of the DAE.
*Proof.* At $\Lambda=0$ the $n$-rows read $\mathsf M\,[(\rho-\beta)\mathbf n+\sum_i\lambda_i\mathbf d_i]=0$ with the (invertible) mass matrix $\mathsf M$; eliminating $\mathbf n=\sum\lambda_i\mathbf d_i/(\beta-\rho)$ leaves the DG(N) system for $\dot d=Bd$,
invertible iff $Q_{N+1}(h\omega^{(0)}_k)\ne0$ (Prop. 5.2 applied in the eigenbasis of $B$, which is diagonalisable with real spectrum by the same symmetrisation as in Prop. 1.1). Invertibility is an open condition and the entries are affine in $\Lambda$, so Cramer's rule gives analyticity. $\square$

*Check:* `t4_pke_dg.py` — $|n_{\rm DG}(\Lambda)-n_{\rm DG}(0)|/n$ for $\Lambda=10^{-7},\dots,10^{-11}$: $2.7\cdot10^{-2},4.4\cdot10^{-3},4.6\cdot10^{-4},4.6\cdot10^{-5},4.6\cdot10^{-6}$ (ratios $\to10$);
$n(0^+)=2.000000$ for $\rho=\beta/2$ against the formula; one slab with $h(\beta-\rho)/\Lambda=3\cdot10^{2},3\cdot10^4,3\cdot10^6$ stays within the $(N+1)/|\mathsf z|$ bound of Prop. 5.3's remark.
**Implementation consequence:** scale the $n$-row by $\Lambda$ (code variable $d_i=\Lambda c_i$, $E_{nn}=\Lambda$): the residual and Jacobian are then regular at $\Lambda\to0$ and no $1/\Lambda$ ever appears. For $\rho\ge\beta$ the DAE is singular (prompt supercritical excursion; no quasi-static limit) and slabs must resolve $\omega_0\approx(\rho-\beta)/\Lambda$.

### 5.6 Positivity of $n$, $d_i$, $\iota,\chi,\dots,h_j$

The exact flow is positive:

**Proposition 5.8 (exact flow; proved).** If $y(0)\ge0$ and the source/yield terms are $\ge0$, then $y(t)\ge0$ for all $t\ge0$ whenever the state matrix is Metzler
(true for (1.3), (3.1)–(3.2), (4.3) with $n\ge0$). *Proof.* $e^{tA}\ge0$ for Metzler $A$ ($A+cI\ge0$, $e^{tA}=e^{-ct}e^{t(A+cI)}$) and variation of constants. $\square$

For DG(N):

**Proposition 5.9 (N=0; proved).** For the irreducible Metzler matrix $A$ of (1.3) and implicit Euler, $(I-hA)^{-1}\ge0$ elementwise iff $h\,s(A)<1$, $s(A)=\omega_0$ the dominant inhour root.
Consequently: for $\rho\le0$ ($\omega_0\le0$) implicit Euler is positive for all $h$; for $\rho>0$ one needs $h\omega_0<1$.
*Proof.* Let $c$ be such that $B=A+cI\ge0$; $I-hA=(1+hc)(I-\theta B)$ with $\theta=h/(1+hc)$. If $\theta\varrho(B)<1$, i.e. $h\omega_0<1$ ($\varrho(B)=\omega_0+c$ by Perron–Frobenius), the Neumann series gives a nonnegative inverse.
If $h\omega_0>1$, the Perron vector $v>0$ satisfies $(I-hA)^{-1}v=v/(1-h\omega_0)<0$; at $h\omega_0=1$ the matrix is singular. $\square$
(`t4_positivity.py`: agreement with the criterion on 600 random PKE matrices.)

**Proposition 5.10 (scalar decay; proved for the statement on the sign, numerically for the table).** For $\dot y=\mathsf zy$, $\mathsf z<0$, the slab-end value is $R_N(\mathsf z)y_n$, and $\mathrm{sign}\,R_N(\mathsf z)=\mathrm{sign}\,P_N(\mathsf z)$ ($Q_{N+1}>0$ on $\mathsf z\le0$).
By (5.1), $R_N<0$ for $\mathsf z\to-\infty$ when $N$ is odd. Negative zeros of $P_N$ (computed): $N=1:-3$; $N=3:-5.648$; $N=5:-8.299$; $N=7:-10.949$; none for even $N\le8$. The minimum of $R_N$ on $\mathsf z<0$ is $-0.098$ ($N=1$), $-0.047$ ($N=3$), $-0.031$ ($N=5$).
For even $N$ the slab-end value stays positive but the slab **interior** goes negative: minimum of $u(s)/y_n$ over $s,\mathsf z$ is $-0.065$ ($N=2$), $-0.051$ ($N=4$), cf. $N=1$: $-0.098$, $N=3$: $-0.055$, $N=5$: $-0.049$.

**Proposition 5.11 (no unconditional positivity for $N\ge1$).**
(i) For odd $N$: Prop. 5.10 gives a scalar counterexample (proved). (ii) For all $N=1..5$ $R_N'$ takes negative values on $\mathsf z<0$ (checked numerically), so $R_N$ is not absolutely monotone on $(-\infty,0]$, which is necessary for
positivity of $R_N(hA)$ for every Metzler $A$. An explicit certificate for $N=2$: $A=\begin{psmallmatrix}-a&0\\ b&-c\end{psmallmatrix}$ with $ha=6.85$, $hc=7.01$ ($hb=1$) and $y_n=(1,0)$ yields
$u_2(t_{n+1})=hb\,\frac{R_2(-ha)-R_2(-hc)}{-ha+hc}=-6.4\cdot10^{-3}<0$ (`t4_positivity.py`). (iii) **Conjecture 5.12:** for every $N\ge1$ and every $h>0$ the DG(N) map fails to be positivity-preserving on the class of Metzler systems
(consistent with the known obstruction that unconditionally positive A-stable one-step methods have order $\le1$ — Bolley & Crouzeix 1978 — [to verify the statement]).

**Numerical findings, point kinetics (`t4_positivity.py`; $\Lambda=2\cdot10^{-5}$ s, equilibrium start, constant $\rho$ step).**
Negative $n$ requires a *deep* shutdown step *and* a slab of a few prompt lifetimes ($z=-h(\beta-\rho)/\Lambda\approx-6\ldots-20$, where $R_N$ is near its minimum):

| $N$ | first negative $n$ at | negative where |
|---|---|---|
| 0 | never (subcritical) | — |
| 1 | $\rho\lesssim-12\beta$, $h\approx1$–$2$ ms | slab end |
| 2 | $\rho\lesssim-20\beta$, $h\approx1$ ms (end value stays $>0$: $0.080$ vs min $-0.0016$) | slab interior |
| 3 | $\rho\lesssim-30\beta$, $h\approx1$–$2$ ms | slab interior |

and no negativity for $\rho=-5\beta$ (about $-3250$ pcm) for any $h\in[10^{-5},1]$ s, all $N\le3$. For larger $h$ ($\mathsf z\to-\infty$) the residue is $\sim(N+1)/|\mathsf z|$ and the quasi-static level dominates, so positivity returns.
The negative window coincides with slab sizes where the prompt layer is badly resolved anyway (relative errors $\sim10$–$100\%$ of the quasi-static level): an accuracy-based slab-size controller rejects these slabs before positivity matters. Decay-heat groups and poisons: only $\lambda h>3$ ($N=1$) matters, §4.4.

**Remedies, evaluated** (all in `t4_positivity.py`):
1. *Detect* with a rigorous lower bound: express each state component's slab polynomial in the Bernstein basis; the minimum Bernstein coefficient is $\le\min_s u(s)$ (convex-hull property). It flags $N=2$'s interior minimum; false alarms on truly positive benign slabs (scrams $\rho\in\{-\beta,-2\beta,-5\beta\}$, $h\in[10^{-5},1]$): $0/78$ ($N=1$), $5/78$ ($N=2$), $10/78$ ($N=3$).
2. **Slab bisection** (recommended): reject the slab and halve $h$ (up to a depth limit). Restores positivity with 2–3 sub-slabs and keeps accuracy: $N=1,\rho=-15\beta$: $n_{\rm end}=0.0636$ vs exact $0.0676$; $N=2,\rho=-20\beta$: $0.0489$ vs $0.0486$.
3. *Degree reduction* $N\to0$ on the offending slab: positive but first order and inaccurate (relative error $2.2$ at $h\approx$ few prompt lifetimes); not recommended except as a last resort at the minimum slab size.
4. *Log-variable transform* $y=\ln n$, $r_i=d_i/n$: positive by construction, but DG(2) in these variables resolves the stiff scram very badly (e.g. $\rho=-20\beta$, $h=2$ ms: $n_{\rm end}=10^{-6}$ vs exact $0.0476$): **negative result, not recommended** (L-stability of the stiffly accurate structure is lost under the nonlinear variable change).
5. *Constraint* formulations (complementarity/inequality-constrained Newton) are not evaluated here; they alter the Jacobian structure and the order analysis; left to the PLAN §4 benchmark item "positivity: constraints vs transform", for which this chapter recommends **detection + bisection** as the baseline.

---

## 6. Monolithic residual and Jacobian blocks

### 6.1 Unknowns and rows

Per slab the kinetics block adds $m\,(N+1)$ unknowns, $m=1+G+4+J_{\rm tot}+2$ (nodal values at the $N+1$ Radau points, or Chebyshev coefficients of the same polynomials — the transform is linear and constant). With $G=6$ and $J_{\rm tot}\sim$ one to a hundred
this is a few hundred unknowns, negligible against the PDE part. Test/trial spaces and the upwind jump term are exactly those of §0.2.

For variant R (Radau nodes $c_i$, weights $w_i$, $D_{ij}=\ell_j'(c_i)$, $L_j=\ell_j(0)$), rows $i=0..N$:

$$
\mathcal R_i(\mathbf Y)=w_i\Big[E\sum_jD_{ij}Y_j-h\,F\big(t_i,Y_i;\ \mathbf z(t_i)\big)\Big]+\ell_i(0)\,E\Big(\sum_jL_jY_j-y_n^-\Big),\qquad Y_i\in\mathbb R^m, \tag{6.1}
$$

with $E=\mathrm{diag}(\Lambda,1,\dots,1)$ and $F$ from (1.2), (3.1), (4.3):

$$
F_n=(\rho-\beta)n+\sum_i\lambda_id_i+\Lambda q,\quad F_{d_i}=\beta_in-\lambda_id_i,\quad F_{\iota}=\tfrac{\gamma_I}{\nu}\Phi_Xn-\lambda_I\iota,\quad
F_\chi=\tfrac{\gamma_X}{\nu}\Phi_Xn+\lambda_I\iota-(\lambda_X+\Phi_Xn)\chi,
$$
$$
F_\pi=\tfrac{\gamma_P}{\nu}\Phi_Sn-\lambda_P\pi,\quad F_\varsigma=\lambda_P\pi-\Phi_Sn\varsigma,\quad F_{h_j}=a_jn-\lambda_jh_j,\quad(\text{3.2 for the chain}).
$$

The observables are evaluated at the kinetics time nodes by interpolation from the PDE time nodes ($\mathcal I_{il}=\ell^{\rm CGL}_l(c_i)$):
$z_r(c_i)=\sum_l\mathcal I_{il}\,\bar z_{r,l}$, $\bar z_{r,l}=\sum_e\mathbf w_{r,e}^\top\zeta_r(U_{e,l})$ (observable-first: $\mathcal R_r$ is applied to the interpolated $z_r$, **not** interpolated itself). The same variant-R rule is used for the heat source (2.3) into the PDE rows through $\mathcal J_{li}=\ell^{R}_i(s^{\rm CGL}_l)$:
$n(s_l)=\sum_i\mathcal J_{li}Y_{n,i}$.

### 6.2 Jacobian blocks

Writing $\partial_yF$ at node $i$ (all entries are constants except those containing $n$, $\chi$, $\varsigma$ or $\rho$):

| row \ column | $n$ | $d_i$ | $\iota$ | $\chi$ | $\pi$ | $\varsigma$ | $h_j$ | observables $z_r$ |
|---|---|---|---|---|---|---|---|---|
| $F_n$ | $\rho-\beta$ | $\lambda_i$ | | $-w_Xn$ | | $-w_Sn$ | | $n\,\mathcal R_r'(z_r)$ |
| $F_{d_i}$ | $\beta_i$ | $-\lambda_i$ | | | | | | |
| $F_\iota$ | $\gamma_I\Phi_X/\nu$ | | $-\lambda_I$ | | | | | |
| $F_\chi$ | $\gamma_X\Phi_X/\nu-\Phi_X\chi$ | | $\lambda_I$ | $-(\lambda_X+\Phi_Xn)$ | | | | |
| $F_\pi$ | $\gamma_P\Phi_S/\nu$ | | | | $-\lambda_P$ | | | |
| $F_\varsigma$ | $-\Phi_S\varsigma$ | | | | $\lambda_P$ | $-\Phi_Sn$ | | |
| $F_{h_j}$ | $a_j$ | | | | | | $-\lambda_j$ | |

(an additional column $n\,\partial\rho_{\rm ext}/\partial x_{\rm rod}$ if control position is a state).
Node-level Jacobian of (6.1):

$$
\frac{\partial\mathcal R_i}{\partial Y_k}=w_i\,D_{ik}\,E+\ell_i(0)L_k\,E-h\,w_i\,\delta_{ik}\,\partial_yF(t_i,Y_i)\quad(\text{kinetics–kinetics}),
$$
$$
\frac{\partial\mathcal R_i}{\partial U_{e,l}}=-h\,w_i\;n(c_i)\,\mathcal R_r'\big(z_r(c_i)\big)\,\mathcal I_{il}\,\mathbf w_{r,e}^\top\,\frac{\partial\zeta_r}{\partial U_{e}}\Big|_{l}\ \ \text{(only in the $n$-row)}\quad(\text{kinetics–PDE}).
$$

PDE residual rows (heat structures, fluid direct heating) contain $-\int\dot q'''\,v\,dx\,dt$. With the PDE time rule of variant C (mass matrix $\mathsf M_{ll'}$ on the CGL nodes) and (2.3), their derivatives with respect to the kinetics unknowns are

$$
\frac{\partial\mathcal R^{\rm PDE}_{x,l}}{\partial Y_{n,i}}=-h\,\frac{\eta_s^{\rm fis}P_{\rm fis,0}\psi_f(x)}{V_s}\sum_{l'}\mathsf M_{ll'}\mathcal J_{l'i},\qquad
\frac{\partial\mathcal R^{\rm PDE}_{x,l}}{\partial Y_{h_j,i}}=-h\,\frac{\eta_s^{\rm dh}P_0\psi_{\rm dh}(x)}{V_s}\sum_{l'}\mathsf M_{ll'}\mathcal J_{l'i}
$$

(for a lumped PDE rule $\mathsf M=\mathrm{diag}(\omega_l)$ and the sum collapses). They are all **constants**: the heat source is linear in the kinetics state. The only nonlinear coupling is through $\rho$, giving a **rank-one-per-observable** structure in the PDE-to-kinetics direction.
All entries are analytic; no finite differencing is needed. `t4_jacobian.py` assembles exactly these blocks for a model with the full kinetics/poison/decay-heat structure, one nonlinear observable and one PDE unknown on CGL nodes, and compares them with complex-step differentiation of the residual: agreement to $10^{-16}$ in all four blocks. L2b should keep a test of the same kind.

### 6.3 Structure and preconditioning

Order the unknowns (kinetics block $K$, PDE block $P$). The Jacobian is the bordered matrix
$$\mathcal J=\begin{pmatrix}\mathcal J_{KK}&\mathcal J_{KP}\\ \mathcal J_{PK}&\mathcal J_{PP}\end{pmatrix},\quad
\operatorname{rank}\mathcal J_{KP}\le (N+1)\,n_{\rm obs},\quad \operatorname{rank}\mathcal J_{PK}\le(N+1)\,n_{\rm src},$$
with $n_{\rm obs}$ the number of observables and $n_{\rm src}$ the number of independent source profiles (fission shape, decay-heat shape; the heat source depends on the kinetics state only through $n$ and $\sum_jh_j$). Both bounds were confirmed on the test model of `t4_jacobian.py`.
$\mathcal J_{KK}$ is small and dense and can be factorised exactly. **Recommendation:** in the block-Jacobi preconditioner (T1 §4) treat $K$ as one extra block with its exact LU; the
Krylov method (GMRES in KINSOL) then handles the low-rank border. **Remark (not proved):** a rank-$r$ border is expected to add at most $O(r)$ outlying eigenvalues and hence $O(r)$ extra Krylov iterations relative to the PDE part alone; the border is strong when the prompt Doppler/void feedback is strong
($\|\mathcal J_{PK}\|$ large), so the iteration count should be monitored in L2b benchmarks. Alternatively eliminate $K$ by a Schur complement (cost $O((N+1)n_{\rm obs})$ PDE solves).

### 6.4 Scaling and initial guesses

* Row scaling by $E_{nn}=\Lambda$ as in (6.1); column scaling: $d_i\sim10^{-3}n$, $\iota,\chi\sim10^{-2}$, $h_j\sim a_j/\lambda_j$; give KINSOL `fscale`/`uscale` accordingly.
* Predictor for the first Newton iterate of a slab: $d_i$ continuous from the previous slab; $n$ from the quasi-static relation $n\approx(\sum\lambda_id_i+\Lambda q)/(\beta-\rho_{\rm pred})$ if $\rho_{\rm pred}<\beta$ (untested suggestion), which jumps directly across the prompt layer.
* Initialisation (steady state): $d_i=\beta_in_0/\lambda_i$; $\iota,\chi,\pi,\varsigma$ at their equilibria for the nominal $\Phi_X,\Phi_S$ (Prop. 4.1); $h_j=a_jn_0/\lambda_j$ or §3.5; $\rho_{\rm ext}(0)$ from the criticality condition $\rho(0)=0$ (or $-\Lambda q/n_0$).
* A supercritical slab has the singular step sizes of §5.3; the Newton line search should detect $\mathcal J$ near-singularity and shrink $h$ rather than damp the update.

---

## 7. Verification problems and results

All scripts print PASS/FAIL lines and exit non-zero on failure. Environment: `python3 -m venv /tmp/t4venv && /tmp/t4venv/bin/pip install sympy mpmath numpy scipy`, then `/tmp/t4venv/bin/python docs/theory/checks/<script>`.
All use the illustrative six-group set (Keepin-type thermal-U-235 $\beta_i=(2.15,14.24,12.74,25.68,7.48,2.73)\cdot10^{-4}$, $\lambda_i=(0.0124,0.0305,0.111,0.301,1.14,3.01)\,\mathrm{s}^{-1}$; Keepin 1965, commonly reproduced — [to verify]).

| script | verifies | result |
|---|---|---|
| `t4_dg_amplification.py` | DG(N) $\equiv R_{N,N+1}$ symbolically ($N\le6$), error constant, $zR\to(-1)^{N+1}(N+1)$, A-/L-stability ($N\le10$), Radau identity ($N\le8$), positivity table, absolute monotonicity, real poles | all PASS (64 checks) |
| `t4_pke_dg.py` | inhour; step-reactivity vs 40-digit matrix exponential, slab-end order $2N+1$; ramp vs Radau reference; $\Lambda\to0$ rate $O(\Lambda)$, prompt jump, leading error constant; feedback order for variants R/G/C; stiff-regime orders; singular steps at real poles | all PASS |
| `t4_positivity.py` | $N=0$ criterion; scram scans for $N\le3$; Metzler counterexample; Bernstein detection; bisection; degree reduction; log transform (negative result) | all PASS |
| `t4_jacobian.py` | analytic Jacobian blocks of §6.2 vs complex-step (kinetics–kinetics, kinetics–PDE, PDE–kinetics, PDE–PDE); border ranks | PASS ($10^{-16}$) |
| `t4_poisons_decayheat.py` | Xe equilibrium/saturation, peak time and existence criterion; I/Xe and Pm/Sm after shutdown vs closed form (geometric slabs, $N\le3$, rates $2.9/4.9/6.9$ in the number of slabs); NNLS decay-heat fit; $30$-group decay heat with 3-year irradiation and $10^{8}$ s cooling (error ratio $\ge16$ under 2× refinement); Bateman chain; coupled PKE + Doppler + I/Xe loop (stiffness ratio $1.5\cdot10^{7}$) vs Radau | all PASS |

`t4_lib.py` is the Python reference of the slab solve (variants R/G/C) used by all scripts; it is *not* the production implementation.

### Stated limits of the verification

* The reference solutions for nonlinear/ramp cases are an implicit RK code (Radau, rtol $10^{-13}$); orders above $\approx6$ cannot be resolved cleanly because the error hits round-off (hence 6.4–6.7 instead of 7 for $N=3$).
* Positivity thresholds ($-12\beta$, ...) are for the illustrative data set and $\Lambda=2\cdot10^{-5}$ s; they scale with $h(\beta-\rho)/\Lambda$ through $R_N$ (Prop. 5.10), but were measured only for the first slab after a step from equilibrium.
* The conjectures (5.5, 5.12) are supported by $N\le5$ numerics only.
* The coupled test uses a toy fuel-temperature model; real PDE coupling (arrowhead Jacobian, preconditioning) is for L2b.

---

## 8. Summary of recommendations and open decisions

1. **Variables:** $d_i=\Lambda c_i$ with $E_{nn}=\Lambda$ (regular as $\Lambda\to0$); poisons in reactivity units (4.3) with worth multipliers $w_X,w_S$; decay-heat groups as $h_j=H_j/P_0$.
2. **Quadrature for the kinetics block:** right-Radau (variant R), not CGL-interpolated collocation (accuracy $2N+1$ vs $2\lfloor N/2\rfloor+2$; prompt-limit order). *Decision needed from T1/L1 owners:* whether the PDE part keeps CGL collocation (then $N$-th order is capped by the PDE part anyway).
3. **Slab control:** accuracy-based $h$; additionally avoid $h\,\omega_0\approx p_N$ for even $N$ in supercritical slabs (§5.3) and apply positivity detection (Bernstein) plus bisection (§5.6). *Open:* choice of $N$ — $N=1$ or odd $N$ avoids the real-pole singularity but has the largest scalar undershoot; even $N$ keeps slab-end positivity for decay but has interior undershoot and real poles.
4. **Decay heat:** line-oriented data file with loader/validator (§3.2); ship no ANS-5.1 numbers; the DCD option is an offline NNLS fit with non-negative coefficients. *Open:* confirmation that the project holds a licensed copy of ANSI/ANS-5.1-2014 (or will use an alternative public summation data set) and the exact number of terms/nuclides in the 2014 edition.
5. **Feedback interface:** observables $z_r$ as weighted averages with user-given weights; $\mathcal R_r$ with analytic derivatives; the heat-source shapes $\psi$ and direct-heating fractions $\eta$ as inputs. *Open:* source of weights and tables for the APR1400 model (L8).
6. **Jacobian/preconditioning:** analytic blocks (§6.2); kinetics as an exact-LU block in the block-Jacobi preconditioner; monitor GMRES iterations vs feedback strength.

---

## References

* D. L. Hetrick, *Dynamics of Nuclear Reactors*, University of Chicago Press, 1971.
* G. R. Keepin, *Physics of Nuclear Kinetics*, Addison-Wesley, 1965.
* J. Ott and R. W. Neuhold, *Introductory Nuclear Reactor Dynamics*, American Nuclear Society, 1985. [publisher/year to verify]
* ANSI/ANS-5.1-2014, *Decay Heat Power in Light Water Reactors*, American Nuclear Society (licensed; no data reproduced here).
* P. Lesaint and P.-A. Raviart, "On a finite element method for solving the neutron transport equation", in *Mathematical Aspects of Finite Elements in Partial Differential Equations*, Academic Press, 1974, pp. 89–123. [page range to verify]
* E. Hairer and G. Wanner, *Solving Ordinary Differential Equations II. Stiff and Differential-Algebraic Problems*, 2nd ed., Springer, 1996 (Radau IIA, Padé approximants/order stars, stage order, DAEs).
* C. Bolley and M. Crouzeix, "Conservation de la positivité lors de la discrétisation des problèmes d'évolution paraboliques", RAIRO Anal. Numér. 12 (1978). [to verify]

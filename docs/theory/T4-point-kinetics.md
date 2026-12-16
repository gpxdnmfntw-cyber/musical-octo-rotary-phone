# T4 — Point kinetics, decay heat and poisoning in time-DG

Status: revised after adversarial review of PR #24; binding scheme for L2b is exact Galerkin with padded interpolation and slab-end recovery (§5.4, §8). Spec: issue #9; plan: `PLAN.md` D9, §3b. Needed by L2b.
Companion checks: `docs/theory/checks/t4_*.py` (Python, SymPy/mpmath/NumPy/SciPy; not part of the C++ build).

Labels used throughout: **Definition**, **Proposition** (proved here), **Proposition (cited)**, **Conjecture**, **Theorem** (proved here), **Observation** (numerical finding),
**Remark**. Results found only by the numerical checks are said so explicitly. Where a detail of a reference could not be checked from the sources available while writing, the text says so in words.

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

**Energy partition (Definition).** For each fissioning nuclide $k$ let $E_{{\rm rec},k}$ [J/fission] be its recoverable energy per fission in the convention declared by the data set (it differs by several percent between, e.g., U-235 and Pu-239, so it is **per nuclide**), $\alpha_{kj}$ [W per (fission/s)] and $\lambda_{kj}$ its decay-heat terms (§3), $r_c$ the actinide capture rate per fission and $e_U,e_{Np}$ the decay energies (§3.3). With fission fractions $\phi_k$ and $F_0$ the nominal fission rate, the power deposited promptly at $n=1$ is

$$
P_{\rm fis,0}:=F_0\sum_k\phi_k\Big(E_{{\rm rec},k}-\epsilon_k\Big),\qquad
\epsilon_k=\begin{cases}\sum_j\alpha^{(m)}_{kj}/\lambda_{kj}+r_c\,(e_U+e_{Np})&\text{convention }\texttt{total}\\ 0&\text{convention }\texttt{prompt\_only}\end{cases},\qquad
P(t)=P_{\rm fis,0}\,n(t)+P_{\rm dh}(t), \tag{1.5}
$$

where $\alpha^{(m)}=\alpha+m\,\alpha^\sigma$ at the largest uncertainty multiplier $m$ the run may use. (1.5) is the **$G=1$ bookkeeping**: the capture correction $G(t)\ge1$ (§3.4) multiplies the fission-product power only and its extra energy is capture energy not counted in $E_{\rm rec}$. Under `total` the energy released per fission integrated over all time is $E_{{\rm rec},k}$ by construction; under `prompt_only` the delayed energies are *additional* to $E_{{\rm rec},k}$ and nothing is subtracted. The code rejects $P_{\rm fis,0}\le0$ and, per nuclide, $E_{{\rm rec},k}-\epsilon_k\le0$. Rated power is $P_0=P_{\rm fis,0}+P_{\rm dh,0}$, with $P_{\rm dh,0}$ the decay heat at the initial irradiation state.

**Remark (units checked).** $\alpha_{kj}$ [W/fission] $\times$ $F$ [fission/s] $=$ W. $h_{kj}:=H_{kj}/P_0$ is dimensionless and obeys
$\dot h_{kj}=a_{kj} n-\lambda_{kj} h_{kj}$ with $a_{kj}=\phi_k\alpha_{kj}F_0/P_0$ [1/s].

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
When $\mathcal R_r$ is not polynomial, it is evaluated inside the slab by padded interpolation and projection, $\Pi_N\mathcal I_M[\mathcal R_r(z_r)]$ with $M\ge2N+1$ CGL nodes (§5.1, §5.4); the observable $z_r$ is interpolated onto the padded CGL nodes, $\mathcal R_r$ is evaluated pointwise there, and the resulting degree-$(M-1)$ interpolant $r_r$ is multiplied *exactly* with the unknowns ($n$, ...) and projected by $\Pi_N$ (§5.1, $\mathsf T^M$ in §6.2E). The interpolation is applied to $r_r$ (a function of the state), not to the product $r_r n$. Non-polynomial *data* ($\rho_{\rm ext}(t)$, the capture factor $G(t)$ of §3.4) go through the same padded CGL interpolation (exact if polynomial of degree $\le M-1$); Gauss or Radau nodes appear only in analysis (Prop. 5.5).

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
ones: U-235, Pu-239, U-238, Pu-241), the fission-product decay power after a *fission pulse* as a finite sum of
exponentials, with best-estimate coefficients and uncertainty information (the number of terms per nuclide is fixed by
the standard; I could not confirm it for the 2014 edition and nothing in this chapter or in the data format assumes it):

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

### 3.2 Decay-heat data interface (proposal; consumed by #30)

**Data policy.** The repository is MIT-licensed, so the default data set must be built from **public evaluated libraries** (work package #30): fission-product decay power from evaluated yields and decay data (summation calculations), fitted to non-negative exponential sums with the offline tool below. ANS-5.1 tables are a copyrighted standard: a user holding a licensed copy may supply them through the same file format; no ANS-5.1 coefficient is shipped or reproduced here. The repository ships only the *loader and validator* plus a synthetic test file clearly marked as not real data. Because the project's C++ is standard-library only, the format is line-oriented (no JSON dependency):

```
# decay-heat data set; '#' starts a comment; keys are case-sensitive; one record per line
format_version   1
title            <free text>
source           <e.g. "ENDF/B-VIII.0 summation, fit tool v2" or "licensed ANSI/ANS-5.1-2014" or "fit to DCD curve y" or "synthetic">
placeholder      yes|no            # production runs refuse "yes" unless --allow-placeholder
energy_convention total|prompt_only   # whether energy_rec_J already contains delayed FP (and actinide) energy
nuclide          <name> energy_rec_J <E_rec_k>          # one record per fissioning nuclide (U235, PU239, U238, PU241, ...)
group            <nuclide> <alpha_W_per_fission> <lambda_per_s> [<alpha_sigma>]   # repeated J_k times per nuclide
actinide         capture_per_fission <r_c>  U239 <e_J> <lambda> NP239 <e_J> <lambda>   # optional
capture_correction  table  <t_cool_s> <G> ...   # optional; or   none
checksum         sha256 <hex>       # SHA-256 over the canonical text of all non-comment records preceding this line
                                    # (UTF-8, one space between fields, LF newlines, numbers as written); optional but verified if present
```

Changes relative to the first version of this chapter: `energy_rec_J` moved from a global record to the `nuclide` record (per-nuclide recoverable energy), the checksum algorithm is named. Other records are unchanged.

Validation rules enforced at load time:
* all $\lambda_{kj}>0$ (distinctness is *not* required); all $\alpha_{kj}\ge0$ and $\alpha^\sigma_{kj}\ge0$ (positivity, §5.6; a fit violating this is rejected with a message, not silently clipped);
* **per nuclide** energy check: with $m_{\max}$ the largest uncertainty multiplier of the run, $\alpha^{(m)}=\alpha+m\alpha^\sigma$,
  $\epsilon_k=\sum_j\alpha^{(m_{\max})}_{kj}/\lambda_{kj}+r_c(e_U+e_{Np})$ under `total` (and $\epsilon_k=0$ under `prompt_only`) must satisfy $\epsilon_k<E_{{\rm rec},k}$, so that (1.5) gives positive prompt power;
* $G>0$ for every table entry (and $G\ge1$ is expected; $G<1$ triggers a warning); $G$ enters (1.5) only through the $G=1$ bookkeeping;
* checksum verified when present; `placeholder yes` refused in production.

**DCD-matching option (D9).** For a tabulated curve $P_{\rm dh}(t)/P_0$ after (effectively) infinite irradiation,
the pulse response is $g(s)=-\frac{d}{ds}[P_{\rm dh}/P_0](s)$ and $P_{\rm dh}/P_0=\sum_j c_je^{-\lambda_jt}$ with
$c_j=a_j/\lambda_j$. An *offline* tool fits $c_j\ge0$ on a fixed log-spaced $\lambda$ grid by non-negative least squares with
relative weighting; the output is a data file as above (`source fit ...`). `t4_poisons_decayheat.py` demonstrates the
procedure with an **illustrative** power-law pulse response $g(s)=0.0622\cdot0.2\,s^{-1.2}$, derived from the textbook Way–Wigner approximation
$P/P_0=0.0622\,[t^{-0.2}-(t+T)^{-0.2}]$ ($t,T$ in seconds; the $t^{-1.2}$ law is due to K. Way and E. P. Wigner, Phys. Rev. 73 (1948) 1318; the coefficient is the commonly quoted textbook value); it is used only to exercise the fit:
with 31 grid values per 10 decades, 30 active groups reproduce it to $7\cdot10^{-5}$ relative on $1\ \mathrm{s}\le t\le10^8$ s. Non-negativity of the fit is what
guarantees $a_j\ge0$ and therefore positivity of the exact flow.

### 3.3 Actinide chain structure

Neutron capture in U-238 produces U-239, which decays to Np-239, which decays to Pu-239. With $r_c$ captures per fission,
the two decay powers $H_U=e_U\lambda_UN_U$ and $H_{Np}=e_{Np}\lambda_{Np}N_{Np}$ satisfy

$$
\dot H_U=e_U\lambda_U r_c\,F-\lambda_UH_U,\qquad
\dot H_{Np}=\lambda_{Np}\frac{e_{Np}}{e_U}\,H_U-\lambda_{Np}H_{Np}, \tag{3.2}
$$

(a Metzler chain). The decay energies $e_U,e_{Np}$ and $r_c$ come from the data file; half-lives (about 23.5 min and
2.355 d) are public nuclear data, to be taken from an evaluated library for production use (not checked here); `t4_poisons_decayheat.py` uses them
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

*Check (illustrative data):* `t4_poisons_decayheat.py` — with $\Phi_X=7.8\cdot10^{-5}\,\mathrm{s}^{-1}$ (about $3\cdot10^{13}$ n cm$^{-2}$s$^{-1}$ and $\sigma_X\approx2.6\cdot10^{6}$ b, textbook-level numbers, not checked against an evaluated library)
the equilibrium worth is $-2147$ pcm against a saturation of $-2727$ pcm, the post-shutdown peak is $1.88\chi_0$ at
$t^*=8.34$ h; numeric maximum on a fine grid agrees to 2 s.

### 4.4 Positivity of the poison variables

The right-hand sides are Metzler in $(\iota,\chi,\pi,\varsigma)$ when $n\ge0$ (off-diagonal coupling $\lambda_I,\lambda_P\ge0$,
sources $\ge0$); the exact flow therefore keeps them $\ge0$. For DG(N) see §5.6: violation requires $\lambda h$ of order 3 or larger;
with $\lambda_I\approx3\cdot10^{-5}\,\mathrm{s}^{-1}$ that means slabs of $\gtrsim10^{5}$ s, which the slab controller should not use
in an active-poison transient.

---

## 5. Upwind time-DG for this system

### 5.1 The discrete problem and the quadrature variants

On each slab solve (0.1) for $u\in\mathbb P_N^m$ with $F$ from (1.2), (3.1), (4.3), and $\rho$ from (2.1)–(2.2). Following the project decision on exact integration (#29), the **binding scheme (variant E, "exact Galerkin")** is:

* every term of $F$ that is a **polynomial** in the unknowns (and in $t$) — here $(\rho_{\rm ext}(t)-w_X\chi-w_S\varsigma-\beta)\,n$, $\Phi_Xn\chi$, $\Phi_Sn\varsigma$ and all linear terms — is formed by the exact Chebyshev/Lagrange product and tested exactly against $\mathbb P_N$ (i.e. exact product followed by the exact $L^2$ projection $\Pi_N$); there is **no quadrature**;
* every **non-polynomial scalar term** $r_r(z_r)$ (Doppler $\propto\sqrt T$, $\ln T$, tables) is first interpolated, $r_h:=\mathcal I_M[r_r(z_r)]$, at $M\ge2N+1$ CGL nodes of the slab (the padded interpolation of #29), and then enters the exact product with $n$ like any polynomial. Order of operations: *interpolate $r$ only; multiply exactly with $n$; project the product* (equivalently: test the product with $\mathbb P_N$ exactly). Do **not** apply $\Pi_N$ to $r_h$ before the product: that changes the discrete equations and was not analysed.

For comparison, three other realisations of $\int F(t,u)\cdot v$ are analysed:

* **R (right-Radau):** $N+1$ right-Radau nodes $c_i$ ($c_{N+1}=1$), weights $w_i$ (exact for degree $\le2N$); $F$ evaluated pointwise at $c_i$ (this is Radau IIA, Prop. 5.4). *Alternative, not binding.*
* **C (CGL-interpolated):** the whole $F(t,u)$ evaluated at the $N+1$ CGL nodes, interpolated in $\mathbb P_N$ and integrated exactly (the collocated nonlinearity of T1 before #29). *Not recommended.*
* **G$_M$ (Gauss, $M$ points):** $M$-point Gauss–Legendre quadrature of $F(t,u(t))\,v$. Exact for the bilinear terms iff $2M-1\ge3N$; the check scripts use $M=3N+8$ for variant E (`SlabDG(N,"exact")`) and $M=N+1$ only as a labelled under-integrated diagnostic.

Strong form versus weak form: (0.1) is the strong form with the upwind lifting term; it is **equivalent** to the weak (flux) form exactly when all integrals are exact, i.e. under variant E. Under R and C the equivalence holds only up to the quadrature.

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

(d) *Uniqueness.* If $P/Q$ and $P'/Q'$ both have types $(N,N+1)$ and agree with $e^{\mathsf z}$ up to $O(\mathsf z^{2N+2})$, then $PQ'-P'Q$ has degree $\le2N+1$ and is $O(\mathsf z^{2N+2})$, hence zero. So $R_N$ is *the* Padé approximant. The closed forms are the classical coefficients of Padé approximants to the exponential (Hairer–Wanner II, Ch. IV; chapter and equation numbering not re-checked here); they were verified symbolically against the DG matrix solve for $N\le6$ (error constants included). $\square$

*Check:* `t4_dg_amplification.py` solves the DG(N) system symbolically (Chebyshev trial, exact integration) and compares with $P_N/Q_{N+1}$, $N=0..6$; checks the error constants.

### 5.3 A-/L-stability, stiffness, stage order

**Proposition 5.3 (cited + verified).** $R_N$ is A-stable for all $N\ge0$ (for the first subdiagonal $j=k+1$ this is Ehle 1969; the full statement of "Ehle's conjecture", A-stability iff $k\le j\le k+2$, was proved with order stars by Wanner, Hairer & Nørsett 1978; see also Hairer–Wanner II, Ch. IV). It is L-stable, because $\deg P_N<\deg Q_{N+1}$; in fact (proved from the leading coefficients above)

$$
\lim_{|\mathsf z|\to\infty}\mathsf z\,R_N(\mathsf z)=(-1)^{N+1}(N+1). \tag{5.1}
$$

Verified here: for $N\le10$ the E-polynomial $Q(i y)Q(-i y)-P(iy)P(-iy)$ has non-negative coefficients (so $|R_N(iy)|\le1$) and all poles lie in $\mathrm{Re}\,\mathsf z>0$.

**Remark (algebraic, not exponential, damping).** By (5.1) a stiff component of amplitude $a$ leaves a slab-end residue $\approx(N+1)a/|\mathsf z|$,
not $e^{-|\mathsf z|}$. For the prompt mode of (1.2), $\mathsf z=-h(\beta-\rho)/\Lambda$ and $a=n^+-n^-$ (the prompt jump), this gives the leading error
$\;\delta n/n\approx(N+1)\Lambda\,(n^+-n^-)/\big(h(\beta-\rho)\,n\big)$. Check: $N=2$, $\Lambda=10^{-11}$ s, $h=1$ ms, $\rho=\beta/2$:
measured $4.614\cdot10^{-6}$, predicted $4.612\cdot10^{-6}$ (`t4_pke_dg.py`).

**Remark (singular step sizes and sign flip, growing modes).** $Q_{N+1}$ has no zero in $\mathrm{Re}\,\mathsf z\le0$. For even $N$ it has exactly one positive real zero $p_N$ (existence: $Q_{N+1}(-x)$ has all-positive coefficients and odd degree $N+1$, hence a real root; uniqueness: numerical for $N\le8$, where also $\gcd(P_N,Q_{N+1})=1$). For odd $N$ no real pole was found ($N\le7$; the absence is the classical property of the Padé denominators of $e^{\mathsf z}$ that I verified only for $N\le7$). The *linearised slab matrix is singular at $h\,\omega_0=p_N$* for a growth rate $\omega_0>0$: it is block-diagonal in the eigenbasis of the linearisation and $\det(\mathsf A-\mathsf z\mathsf B)$ is a constant multiple of $Q_{N+1}$ (Prop. 5.2(a) with coprimality).

| $N$ | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---|---|---|---|---|---|---|---|
| real pole $p_N$ of $R_N$ | 1 | none | 3.6378 | none | 6.2867 | none | 8.9368 | none |

(`t4_dg_amplification.py`; the Jacobian condition number jumps by $\ge10^{3}$ at these values, `t4_pke_dg.py`; e.g. $\rho=300$ pcm gives $\omega_0=0.141\,\mathrm{s}^{-1}$ and singular slabs at $h=7.1$ s ($N=0$), $25.7$ s ($N=2$).)

*Sign flip.* For even $N$, $P_N$ has positive coefficients, hence $P_N>0$ for $\mathsf z>0$, and $Q_{N+1}$ changes sign at $p_N$ (leading coefficient $(-1)^{N+1}<0$), so
$R_N>0$ on $(0,p_N)$ and **$R_N<0$ for all $\mathsf z>p_N$** (e.g. $R_0(1.1)=-10$, $R_2(1.1\,p_2)=-50.8$, $R_4(1.1\,p_4)=-437$; `t4_positivity.py`). A supercritical slab with $h\omega_0>p_N$ therefore flips the sign of the growing mode — the even-$N$ generalisation of Prop. 5.9. **Time-step guard (all $N$).** Let $\omega$ be the largest real positive eigenvalue of the *coupled* linearised slab operator (kinetics, feedback, thermal-hydraulic modes: positive moderator/void feedback can contribute), not only the inhour root $\omega_0$. For even $N$ keep $h\omega\le p_N/2$: the slab-end value is sign-correct only for $h\omega<p_N$, and the *interior* polynomial already turns negative before the pole for $N\ge4$ (at $\mathsf z=5.19,\ 6.78,\ 8.48$ for $N=4,6,8$, i.e. $0.83p_4,\ 0.76p_6,\ 0.73p_8$; independent check by the reviewer); at $p_N/2$ the interior minimum is $\ge1$ and $R_N$ is accurate (relative error $8\cdot10^{-3}$ for $N=2$, $3.6\cdot10^{-4}$ for $N=4$). For odd $N$ there is no real pole, but the interior polynomial of a supercritical slab goes negative at $\mathsf z^*_N\approx1.50,\,3.24,\,5.03,\,6.81$ for $N=1,3,5,7$ (for $N=1$: $u(0^+)=0$ exactly at $\mathsf z=1.5$, $u(0^+)=-1$ at $\mathsf z=2$ while $u(1)=5>0$); keep $h\omega\le\mathsf z^*_N$. The interior $n$ feeds the heat source $\int n\,v$, so this matters. The a-posteriori Bernstein/sign check (§5.6) remains the backstop.
*Odd $N$: complex poles.* The poles of $R_N$ for odd $N$ are complex with positive real part (e.g. $N=1$: $\mathsf z=2\pm i\sqrt2$). With feedback the linearised slab operator can have complex growing eigenvalues $\omega$ (oscillatory instability) and the slab matrix is singular if $h\omega$ hits such a pole; the guard is $|h\omega-\mathsf z_{\rm pole}|$ bounded away from zero for every complex $\omega$ with $\mathrm{Re}\,\omega>0$.

**Remark (stage order).** DG(N) with right-Radau quadrature is Radau IIA with $N+1$ stages (Prop. 5.4), which has stage order $N+1$ (Hairer–Wanner II): the polynomial $u(t)$ inside the slab is $O(h^{N+1})$ accurate; only slab-end values are superconvergent. See §5.4.

### 5.4 Accuracy: order $2N+1$ at slab ends, exact Galerkin, and what breaks it

**Proposition 5.4 (cited; identity verified).** DG(N) with the $(N+1)$-point right-Radau quadrature (variant R) is algebraically the $(N+1)$-stage Radau IIA Runge–Kutta method: the stage values are $U_i=u(c_i)$ and $y_{n+1}=u(1)$
(Lesaint & Raviart 1974; Hairer & Wanner II, Radau IIA, order $2N+1$ for general nonlinear $f$, stage order $N+1$).
*Sketch of the equivalence:* with $\omega(s)=\prod(s-c_i)$ and $J=u(0^+)-u^-$, the polynomial $p=u-J\,\omega/\omega(0)\in\mathbb P_{N+1}$ satisfies
$p(0)=u^-$, $p(c_i)=u(c_i)$, and $p'(c_i)=f(p(c_i))$ iff $w_ic_i\,\omega'(c_i)^2=\omega(0)^2$; $p(1)=u(1)$. I verified this identity to $10^{-25}$ for $N\le8$
(`t4_dg_amplification.py`); a general proof is the content of the cited equivalence.

**Proposition 5.4b (cited).** DG(N) with exact integration (variant E) applied to a smooth ODE has slab-end order $2N+1$ for the upwind member (Delfour, Hager & Trochu 1981, who treat a family of DG methods with weighted-average fluxes reaching order $2k+2$ for degree $k$; the upwind case is $2N+1$). For linear constant-coefficient problems E coincides with R (the integrand has degree $2N$) and with the Padé result of Prop. 5.2.

**Measured slab-end orders (`t4_pke_dg.py`, `t4_galerkin.py`).** Relative error of $n$ (or the stated variable) against an accurate Radau reference (rtol $10^{-13}$), last asymptotic window above round-off:

| problem | E exact Galerkin | R right-Radau | C CGL-interpolated |
|---|---|---|---|
| step reactivity (linear), $N=1,2,3$ | 2.96, 5.04, 7.05 (E = R) | same | same |
| nonlinear (θ) feedback, non-stiff, $N=1,2,3$ | 2.97, 4.95, 6.65 | 2.95, 4.95, 6.70 | **1.97, 3.97, 3.95** ($N=4,5$: 5.75, 5.80) |
| stiff $\Lambda=10^{-9}$ s, ramp: $n(t_{n+1})$ | **2.00, 2.99, 3.95** | 2.98, 4.66, 5.94 | 2.00, 2.4$^\dagger$, 4.01 |
| stiff ramp: $d_1(t_{n+1})$ | 2.99, 4.80, (round-off) | — | — |
| stiff ramp: **recovered** $n$ (§5.5) | 3.18, 7.05$^\ddagger$, (round-off) | — | — |
| stiff + θ feedback: θ; recovered $n$; unrecovered $n$ ($N=1,2$) | 3.00, 4.79; 2.97, 4.97; 2.00, 3.01 | — | — |

($^\dagger$ last window before round-off; the preceding pairs give 3.8–3.96. $^\ddagger$ short window; errors reach $10^{-14}$.) The "exact Galerkin" runs use a quadrature of $M=3N+8$ Gauss points, exact for the bilinear terms. An earlier version of this chapter labelled an *under-integrated* $M=N+1$ rule "Gauss"; in the stiff limit it reproduces the E column.

* **E is $2N+1$** for the nonlinear non-stiff kinetics/feedback problem. For the **stiff/DAE limit** the slab-end value of the slaved amplitude $n(t_{n+1})$ drops to order $N+1$, while everything that propagates ($d_i$, θ, ...) keeps $2N+1$ (Observation 5.5a below).
* **Non-polynomial feedback** ($\rho\ni-a_D(\sqrt{\theta+1}-1)$, non-stiff, `t4_galerkin.py`; order of $n$, $N=1,2,3$):

| evaluation of $r_D$ inside E | order |
|---|---|
| exact (high-order quadrature) | 2.97, 5.06, 6.37 |
| padded interpolation at $N+1$ **CGL** nodes | **1.98, 4.00, 4.04** |
| padded interpolation at $N+1$ Gauss–Legendre nodes | 2.97, 5.06, 6.47 |
| padded interpolation at $N+1$ right-Radau nodes | 2.97, 4.89, 6.81 |
| padded interpolation at $2N+1$ CGL nodes | 2.98, 5.06, 6.37 |

**Proposition 5.5 (effect of the interpolation node set; proved, with the standard one-step convergence argument).** Let the term $\Phi(t):=F(t,y(t))$ (or the non-polynomial scalar term along the exact solution) be smooth, and replace its exact integration against $v\in\mathbb P_N$ by integration of its interpolant $\mathcal I_S\Phi$ at an $M$-point node set $S\subset[0,1]$ with node polynomial $\omega_S(s)=\prod_{s_j\in S}(s-s_j)$. Then the slab-end value of E is perturbed by

$$
\delta=-\,h^{N+2}\,\frac{\Phi^{(N+1)}(t_n)}{(N+1)!}\,\psi(0)\int_0^1\omega_S\,ds+\dots,\qquad M=N+1, \tag{5.2}
$$

where $\psi$ is the adjoint solution; in general $\delta=O(h^{M+1})$. Consequently:

1. **$M\ge2N+1$, any node family:** $\delta=O(h^{2N+2})$; the slab-end order stays $2N+1$.
2. **$M=N+1$ Gauss–Legendre nodes:** $\omega_S\perp\mathbb P_N$, so $\delta=O(h^{2N+3})$; order $2N+1$.
3. **$M=N+1$ right-Radau nodes:** $\omega_S\perp\mathbb P_{N-1}$, so $\delta=O(h^{2N+2})$; order $2N+1$.
4. **$M=N+1$ CGL nodes** ($\omega_S\propto(1-\xi^2)U_{N-1}(\xi)$, $\xi=2s-1$): $\int_0^1\omega_S\,ds\ne0$ for odd $N$ and $=0$ for even $N$ (parity of $U_{N-1}$); for odd $N$, $\delta\sim h^{N+2}$ and the slab-end order is $N+1$; for even $N$ the first non-vanishing term is $\propto\int\omega_S(s-\tfrac12)ds\ne0$, $\delta\sim h^{N+3}$, order $N+2$. In both cases **order $=2\lfloor N/2\rfloor+2$**, whenever $\Phi^{(N+1)}\not\equiv0$ along the solution. The same holds for variant C (the node set is the one used for the whole right-hand side).

*Proof.* Let $u$ be the E solution and $\tilde u$ the perturbed one, $\varepsilon=\tilde u-u$. Linearising, $\varepsilon$ satisfies the DG equation with right-hand side defect $\delta(v)=\int_{I_n}(\mathcal I_S\Phi-\Phi)\,v\,dt$. Repeat the duality argument of Prop. 5.2(c) with the adjoint $\psi$ of the linearised problem: $\varepsilon(1)\!\cdot\!\psi(1)=\delta(\Pi\psi)+\varepsilon(0)\!\cdot\!(\psi-\Pi\psi)(0)+\int(\varepsilon'-J\varepsilon-\delta\Phi)(\psi-\Pi\psi)$, and the last two terms are $O(h^{2N+2})$ (each factor $\varepsilon(0)$, $\psi-\Pi\psi$, $\delta\Phi$ is $O(h^{N+1})$ or smaller). For the leading term use Newton's interpolation error $\mathcal I_S\Phi-\Phi=-\omega_S(s)\,\Phi[s_0,\dots,s_{M-1},s]$ with the divided difference $\Phi[\dots,s]=h^{M}\Phi^{(M)}(t_n)/M!+O(h^{M+1})$ smooth in $s$, and $\Pi\psi=\sum_j\pi_js^j$ with $\pi_j=O(h^j)$; expanding the product, only terms of $s$-degree $>N$ survive against $\omega_S$ when $\omega_S\perp\mathbb P_N$ (Gauss: degree $a+b\ge N+1$ costs $h^{N+1+N+1}$ times the factor $h$ of $dt$, giving $2N+3$; Radau: $a+b\ge N$, giving $2N+2$), whereas for CGL the term $a=b=0$ survives for odd $N$ and gives (5.2). Finally, a local slab-end defect of order $h^{p+1}$ yields global order $p$ because the exact-integration DG one-step map is Lipschitz in its argument (smooth $F$) — the standard argument for one-step methods. The moments $\int\omega_S s^k ds$ for CGL, Gauss and Radau nodes ($N\le8$) and the orders in the table above are reproduced by `t4_galerkin.py`. $\square$

*Remark.* This is the time-direction analogue of the aliasing discussion of T1 §5, and explains why T1's CGL collocation in time measures $2.00/4.00/4.00/6.00$ ($N=1..4$): $2\lfloor N/2\rfloor+2$.

**Observation 5.5a (stiff limit: slab-end amplitude; measured, mechanism only sketched).** At $\Lambda=0$ the $n$-row of variant E reads $\Pi_N[(\rho-\beta)n+\sum\lambda_id_i]=0$: the algebraic relation holds in the $L^2$ sense only, so the *value* of $n$ at $s=1$ carries the $O(h^{N+1})$ projection error, whereas $d_i$, θ, poisons and decay heat — which are tested against $\mathbb P_N$ and see $n$ only through $\int n\,v$ — keep $2N+1$ (table above). Variant R enforces the relation at the node $c_{N+1}=1$ (stiff accuracy) and therefore also gives $n(t_{n+1})$ at order $2N+1$.

**Slab-end recovery (part of the binding scheme).** The slab-end amplitude is *recovered* from the differential variables: from (1.2), $(\beta-\rho)n=\sum_i\lambda_id_i+\Lambda q-\Lambda\dot n$; eliminating $\dot n=[\sum_i\lambda_i(\beta_in-\lambda_id_i)+n\dot\rho]/(\beta-\rho)$ (first order in $\Lambda$) gives the explicit formula

$$
n_{n+1}^{\rm rec}=\frac{\sum_i\lambda_id_i+\Lambda q+\Lambda S_2/(\beta-\rho)}{(\beta-\rho)+\Lambda\,(S_1+\dot\rho)/(\beta-\rho)},\qquad S_1=\sum_i\lambda_i\beta_i,\ \ S_2=\sum_i\lambda_i^2d_i, \tag{5.3}
$$

evaluated at $t_{n+1}$ with $d_i$ and $\rho$ (hence θ, $\chi$, ... ) from the slab polynomial and $\dot\rho$ from the differential variables ($\dot\rho=\sum_r\mathcal R_r'\dot z_r-w_X\dot\chi-\dots$, with $\dot\theta$ etc. from their equations evaluated with $n^{\rm rec,0}=\sum\lambda_id_i/(\beta-\rho)$). At $\Lambda=0$ it reduces to $n=\sum\lambda_id_i/(\beta-\rho)$. It is $O(\Lambda^2)$-accurate and inherits $2N+1$ from $d_i,\theta$ (table). **What is used where:**

* $d_i,\theta,\iota,\chi,\pi,\varsigma,h_j$ propagate to the next slab (upwind values) and to the PDE rows; they are $2N+1$.
* The heat source into the PDE rows is $\int n\,v$ over the slab (exact), not $n(t_{n+1})$.
* The upwind jump of $n$ in the next slab enters only multiplied by $E_{nn}=\Lambda$, i.e. as $\Lambda\,(n_h(0^+)-n^-_{\rm up})$; it is zero at $\Lambda=0$ and $O(\Lambda\,h^{N+1})$ otherwise; the scripts propagate the **unrecovered** $u(1^-)$ (so the discrete scheme remains exactly the Galerkin scheme of §0.2) and still observe $2N+1$ for $d_1$, θ and the recovered $n$.
* **Default output.** The slab-end value $u(1^-)$ of the exact-Galerkin solution is the default for power, trip logic and edits. $n^{\rm rec}$ is an *option*, used only where the criterion below holds.

**Criterion for using (5.3) (checkable per slab).** Use $n^{\rm rec}$ instead of $u(1^-)$ iff (i) $\rho(t_{n+1})<\beta$; (ii) the prompt mode is stiff on the slab, $z=h(\beta-\rho)/\Lambda\ge z_{\min}$ ($z_{\min}=10$ in the checks); (iii) the slab lies outside the prompt layer, $t_{n+1}-t_{\rm jump}\ge5\Lambda/(\beta-\rho)$; (iv) the estimated floor is below the output tolerance, $\kappa^2\le\varepsilon_{\rm out}$, where $\kappa=|n^{\rm rec}-n^{{\rm rec},0}|/n^{\rm rec}$ is the size of the first-order $\Lambda$ correction and $n^{{\rm rec},0}=\sum\lambda_id_i/(\beta-\rho)$. Reason: (5.3) is a first-order expansion in $\Lambda$; its error has an **$h$-independent floor $\approx2\kappa^2$**, whereas $u(1^-)$ converges at order $N+1$ (stiff) or $2N+1$ (non-stiff) in $h$. `t4_galerkin.py`, ramp $\rho=0.004t$, $T=0.8$ s, relative error of $n(T)$ (slab-end $u(1^-)$ | recovery):

| $\Lambda$ | $N$ | 4 slabs | 16 slabs | 64 slabs |
|---|---|---|---|---|
| $2\cdot10^{-5}$ s ($\kappa=9\cdot10^{-3}$) | 1 | $8.0\cdot10^{-3}$ \| $1.3\cdot10^{-4}$ | $4.0\cdot10^{-4}$ \| $1.6\cdot10^{-4}$ | $1.1\cdot10^{-5}$ \| $1.6\cdot10^{-4}$ |
| | 2 | $5.6\cdot10^{-4}$ \| $1.6\cdot10^{-4}$ | $5.5\cdot10^{-6}$ \| $1.6\cdot10^{-4}$ | $1.3\cdot10^{-8}$ \| $1.6\cdot10^{-4}$ |
| | 3 | $3.0\cdot10^{-5}$ \| $1.6\cdot10^{-4}$ | $4.7\cdot10^{-8}$ \| $1.6\cdot10^{-4}$ | $9.5\cdot10^{-12}$ \| $1.6\cdot10^{-4}$ |
| $10^{-9}$ s (stiff limit) | 1,2,3 | $u(1^-)$ order $N+1$; recovery order $\approx2N+1$ (table above) | | |

At the realistic $\Lambda=2\cdot10^{-5}$ s the recovery is *worse* than $u(1^-)$ once $h$ is moderately small (and inside the prompt layer it can be wrong by $10\%$), so the criterion (iv) excludes it for $\varepsilon_{\rm out}=10^{-6}$ (checked); at $\Lambda=10^{-9}$ s ($\kappa=5\cdot10^{-7}$) it selects the recovery. Consumers that propagate state never use $n^{\rm rec}$. Using the derivative of the slab polynomial instead of the algebraic $\dot n$ in $(\beta-\rho)n=\sum\lambda_id_i+\Lambda q-\Lambda\dot n$ has no floor but only order $N$, so it is not an alternative.

**Recommendation to L2b (binding).** Variant E, with padded interpolation on $M\ge2N+1$ CGL nodes **only** (D15; Gauss/Radau nodes appear only in the analysis of Prop. 5.5) for non-polynomial feedback, $\rho_{\rm ext}(t)$ and $G(t)$, the slab-end value $u(1^-)$ of the Galerkin solution as the default output, and the recovery (5.3) as an option under the criterion below. Variant R is retained only as a compared alternative (it needs nodal evaluation and a different node set, but gives stiffly accurate $n(t_{n+1})$ without recovery). Variant C is rejected for the kinetics block ($2\lfloor N/2\rfloor+2$).

### 5.5 Prompt-jump limit $\Lambda\to0$

For $\Lambda=0$, (1.2) is an index-1 DAE: $0=(\rho-\beta)n+\sum\lambda_id_i$ with $\dot d_i=\beta_in-\lambda_id_i$ (for $\rho<\beta$,
$n=\sum\lambda_id_i/(\beta-\rho)$, and the reduced system $\dot d=Bd$ with $B=-\mathrm{diag}(\lambda)+\beta\lambda^{\top}/(\beta-\rho)$).

**Proposition 5.6 (prompt jump; proved).** Let $y(0^-)=(n^-,d^-)$ with $d_i^-=\beta_in^-/\lambda_i$ and $q=0$, and let $\rho$ jump to $\rho_+<\beta$ at $t=0$. For $\Lambda\to0$ the solution
satisfies $n(0^+)=n^-\beta/(\beta-\rho_+)$ (and $d$ is continuous).
*Proof.* Insert $d(0^+)=d^-$ into the algebraic relation: $(\beta-\rho_+)n(0^+)=\sum\lambda_id^-_i=\beta n^-$. $\square$

**Proposition 5.7 (consistency of DG(N) with the DAE limit; proved for fixed $h$ and constant $\rho$).** Fix the slab size $h$. Write the slab system for (1.2) with **constant** $\rho$ as $\mathcal M(\Lambda)\,\mathbf Y=\mathbf b$, where $\mathcal M$ is affine in $\Lambda$ (only the $n$-rows contain $\Lambda$, multiplying $\mathsf D=\mathsf A_N+\ell(0)\ell(0)^\top$ which is invertible by Lemma 5.1).
If $\rho\ne\beta$ and $h\,\omega^{(0)}_k$ is not a zero of $Q_{N+1}$ for every eigenvalue $\omega_k^{(0)}$ of $B$, then $\mathcal M(0)$ is invertible; the DG(N) solution of (1.2) is analytic in $\Lambda$ near $0$ and
$\ u_{\rm DG}(\Lambda)=u_{\rm DG}(0)+O(\Lambda)$, where $u_{\rm DG}(0)$ is the DG(N) solution of the DAE. The constant in $O(\Lambda)$ scales like $1/h$ (leading term $(N+1)\Lambda(n^+-n^-)/(h(\beta-\rho))$, Prop. 5.3 remark), so the limit is uniform only for $h\gg\Lambda/(\beta-\rho)$.
*Proof.* At $\Lambda=0$ the $n$-rows read $\mathsf M\,[(\rho-\beta)\mathbf n+\sum_i\lambda_i\mathbf d_i]=0$ with the (invertible) mass matrix $\mathsf M$; eliminating $\mathbf n=\sum\lambda_i\mathbf d_i/(\beta-\rho)$ leaves the DG(N) system for $\dot d=Bd$,
invertible iff $Q_{N+1}(h\omega^{(0)}_k)\ne0$ (Prop. 5.2 applied in the eigenbasis of $B$, which is diagonalisable with real spectrum by the same symmetrisation as in Prop. 1.1). Invertibility is an open condition and the entries are affine in $\Lambda$, so Cramer's rule gives analyticity. $\square$
*Scope with feedback.* If $\rho$ depends on the state (θ, $\chi$, ...) but not directly on $n$, the algebraic row is still linear in $n$ with coefficient $\rho-\beta$ and the same argument applies to the linearised slab system provided $\partial F_n/\partial n=\rho-\beta+n\,\partial\rho/\partial n\ne0$ (here $\partial\rho/\partial n=0$) and the reduced Jacobian has no eigenvalue $\omega$ with $Q_{N+1}(h\omega)=0$; this is stated, not proved, for the nonlinear problem.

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

**Theorem 5.11 (no unconditional positivity for $N\ge1$).** For every $N\ge1$ and every $h>0$ there is a Metzler matrix $A$ and a vector $y_n\ge0$ with $R_N(hA)y_n\not\ge0$. (Hence DG(N) does not preserve positivity on the Metzler class, for any step size, in contrast to $N=0$, Prop. 5.9.)

*Proof.* (a) *Reduction.* The Metzler class is invariant under $A\mapsto hA$, so $h$ plays no role. For $\mathsf z<0$ and the $(k+1)\times(k+1)$ matrix $B=\mathsf zI+S$ with $S$ the lower shift ($S_{i+1,i}=1$; Metzler), $R(B)=\sum_{j\le k}R^{(j)}(\mathsf z)S^j/j!$, so $R(B)_{k+1,1}=R^{(k)}(\mathsf z)/k!$. Hence if $R_N^{(k)}(\mathsf z)<0$ for some $k\ge0$ and $\mathsf z<0$, then $R_N(B)e_1\not\ge0$ with $e_1\ge0$.
(b) *Odd $N$:* $k=0$; $R_N(\mathsf z)<0$ for $\mathsf z\to-\infty$ by (5.1) (Prop. 5.10).
(c) *Even $N$:* a derivative of some order is negative somewhere. For $N=2,4,6,8$ an exact rational witness with $k=1$ is verified in `t4_positivity.py` (e.g. $R_2'(-39/8)<0$; the $2\times2$ matrix of the earlier certificate is the divided-difference form of the same fact). For general even $N$ one uses that unconditional positivity of a one-step method $R(hA)$ on all Metzler $A$ means $R^{(k)}\ge0$ on $(-\infty,0]$ for all $k$ (by (a)), and by the order barrier of Bolley & Crouzeix (1978) a rational approximation of order $\ge2$ to $e^{\mathsf z}$ cannot have this property (cited as I recall it; the pages could not be checked). $\square$

An explicit $2\times2$ certificate for $N=2$: $A=\begin{psmallmatrix}-a&0\\ b&-c\end{psmallmatrix}$ with $ha=6.85$, $hc=7.01$ ($hb=1$), $y_n=(1,0)$: $u_2(t_{n+1})=hb\,\frac{R_2(-ha)-R_2(-hc)}{-ha+hc}=-6.4\cdot10^{-3}<0$ (`t4_positivity.py`).

**Numerical findings, point kinetics (`t4_positivity.py`; $\Lambda=2\cdot10^{-5}$ s, equilibrium start, constant $\rho$ step).**
Negative $n$ requires a *deep* shutdown step *and* a slab of a few prompt lifetimes ($z=-h(\beta-\rho)/\Lambda\approx-6\ldots-20$, where $R_N$ is near its minimum):

| $N$ | first negative $n$ at | negative where |
|---|---|---|
| 0 | never (subcritical) | — |
| 1 | $\rho\lesssim-12\beta$, $h\approx1$–$2$ ms | slab end |
| 2 | $\rho\lesssim-20\beta$, $h\approx1$ ms (end value stays $>0$: $0.080$ vs min $-0.0016$) | slab interior |
| 3 | $\rho\lesssim-30\beta$, $h\approx1$–$2$ ms | slab interior |

and no negativity for $\rho=-5\beta$ (about $-3250$ pcm) for any $h\in[10^{-5},1]$ s, all $N\le3$. For larger $h$ ($\mathsf z\to-\infty$) the residue is $\sim(N+1)/|\mathsf z|$ and the quasi-static level dominates, so positivity returns.
The negative window coincides with slab sizes where the prompt layer is badly resolved anyway (relative errors $\sim10$–$100\%$ of the quasi-static level): an accuracy-based slab-size controller rejects these slabs before positivity matters. Decay-heat groups and poisons: individual fast groups do undershoot for $\lambda h>3$ ($N=1$) but at negligible amplitude relative to the total, hence the detection rule above; poisons §4.4. The scram table was computed with the linear constant-$\rho$ problem, for which variants E, R and C coincide.

**Remedies, evaluated** (all in `t4_positivity.py`):
1. *Detect* with a rigorous lower bound, **applied only to the controlled components with a scale-relative tolerance**: express the slab polynomial in the Bernstein basis; the minimum Bernstein coefficient is $\le\min_s u(s)$ (convex-hull property). It flags $N=2$'s interior minimum; false alarms on truly positive benign slabs (scrams $\rho\in\{-\beta,-2\beta,-5\beta\}$, $h\in[10^{-5},1]$): $0/78$ ($N=1$), $5/78$ ($N=2$), $10/78$ ($N=3$).
   **Specification** (interior undershoot down to $-\tau\cdot\max$ passes by design, so the PDE heat source must tolerate it): test $n$, the precursors $d_i$, the poisons and the **total** decay power $\sum_jh_j$ — *not* the individual decay-heat groups or the actinide chain; flag a slab if the minimum Bernstein coefficient of a tested quantity $c$ is below $-\tau\,\max_{s}|c(s)|$ over the slab (default $\tau=10^{-3}$; for $c=\sum_jh_j$ the scale is that of the total). Reason (`t4_positivity.py`): with fast groups ($\lambda_j\ge1\,\mathrm{s}^{-1}$) and $N=1$, a sign test on each group flags 48 of 60 geometric cooldown slabs (the sign alternates with tiny amplitude, since $R_1(-10)=-0.096$) and would drive $h$ to $\sim0.3$ s over a $10^8$ s cooldown, whereas the total-power and tolerance-relative tests flag none.
2. **Slab bisection** (recommended): reject the slab and halve $h$ (up to a depth limit). Restores positivity with 2–3 sub-slabs and keeps accuracy: $N=1,\rho=-15\beta$: $n_{\rm end}=0.0636$ vs exact $0.0676$; $N=2,\rho=-20\beta$: $0.0489$ vs $0.0486$.
3. *Degree reduction* $N\to0$ on the offending slab: positive but first order and inaccurate (relative error $2.2$ at $h\approx$ few prompt lifetimes); not recommended except as a last resort at the minimum slab size.
4. *Log-variable transform* $y=\ln n$, $r_i=d_i/n$: positive by construction, but DG(2) in these variables resolves the stiff scram very badly (e.g. $\rho=-20\beta$, $h=2$ ms: $n_{\rm end}=10^{-6}$ vs exact $0.0476$): **negative result, not recommended** (L-stability of the stiffly accurate structure is lost under the nonlinear variable change).
5. *Constraint* formulations (complementarity/inequality-constrained Newton) are not evaluated here; they alter the Jacobian structure and the order analysis; left to the PLAN §4 benchmark item "positivity: constraints vs transform", for which this chapter recommends **detection + bisection** as the baseline.

---

## 6. Monolithic residual and Jacobian blocks

### 6.1 Unknowns and rows (variant R; the binding variant E is in §6.2E)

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

### 6.2 Jacobian blocks (variant R)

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

### 6.2E Binding scheme: exact Galerkin residual and Jacobian (variant E)

The stored and exchanged unknowns (kinetics, poisons, decay heat, and the PDE time-dependent fields) are the **Chebyshev coefficients** of the slab polynomials (D15). The CGL-nodal values on the $N+1$ time nodes $s_j$ with Lagrange basis $\ell_j$ are the equivalent description used below to write the tensors; they are related by the fixed $(N+1)\times(N+1)$ Chebyshev transform, which commutes with all formulas. Let
$\mathsf A_{ik}=\int_0^1\ell_i\ell_k'\,ds$, $\mathsf M_{ik}=\int\ell_i\ell_k$, $L_k=\ell_k(0)$, and the exact **triple-product tensors**

$$
\mathsf T_{ijk}=\int_0^1\ell_i\ell_j\ell_k\,ds,\qquad
\mathsf T^{M}_{ikm}=\int_0^1\ell_i\ell_k\,q_m\,ds,\qquad
\mathsf B_{ik}=\int_0^1\ell_i\ell_k\,\rho_{\rm ext}(t_n+hs)\,ds ,
$$

($q_m$ = Lagrange basis of the $M\ge2N+1$ padding nodes; $\rho_{\rm ext}$ is replaced by its padded-CGL interpolant, $\Pi_N\mathcal I_M\rho_{\rm ext}$, so $\mathsf B_{ik}=\sum_m\mathsf T^M_{ikm}\rho_{{\rm ext},m}$ with $\rho_{{\rm ext},m}=\rho_{\rm ext}(t_n+hs^{\rm pad}_m)$ (exact if $\rho_{\rm ext}$ is a polynomial of degree $\le M-1$); the same holds for $G(t)$ in the decay-heat power). Padded values: $z_{r}(s_m^{\rm pad})=\sum_l\mathcal I^{M}_{ml}\bar z_{r,l}$ with $\mathcal I^M_{ml}=\ell_l(s^{\rm pad}_m)$, $r_{r,m}=\mathcal R_r(z_r(s_m^{\rm pad}))$. The residual rows ($i=0..N$) are

$$
\begin{aligned}
\mathcal R^{n}_i&=\Lambda\Big[\sum_k\mathsf A_{ik}n_k+L_i\big(\textstyle\sum_kL_kn_k-n^-\big)\Big]-h\Big[\sum_k\big(\mathsf B_{ik}+\sum_{r,m}\mathsf T^{M}_{ikm}r_{r,m}-\beta\,\mathsf M_{ik}\big)n_k-w_X\sum_{jk}\mathsf T_{ijk}\chi_jn_k-w_S\sum_{jk}\mathsf T_{ijk}\varsigma_jn_k+\sum_{i'}\lambda_{i'}\sum_k\mathsf M_{ik}d_{i',k}+\Lambda q\textstyle\int\ell_i\Big],\\
\mathcal R^{\chi}_i&=\big[\mathsf A\chi+L(L\!\cdot\!\chi-\chi^-)\big]_i-h\Big[\tfrac{\gamma_X}{\nu}\Phi_X(\mathsf Mn)_i+\lambda_I(\mathsf M\iota)_i-\lambda_X(\mathsf M\chi)_i-\Phi_X\sum_{jk}\mathsf T_{ijk}n_j\chi_k\Big],
\end{aligned}
$$

and the remaining rows (linear in the unknowns: $d_i,\iota,\pi,h_j$; bilinear $\Phi_Sn\varsigma$) are analogous with $\mathsf M$ or $\mathsf T$. The PDE rows with source (2.3) use the same exact mass: $-h\,\mathsf M\,\dot q'''$ with $\dot q'''$ linear in $n_k,h_{j,k}$ — no interpolation matrix between node sets is needed.

Jacobian (all analytic):

| block | formula |
|---|---|
| $\partial\mathcal R^n_i/\partial n_k$ | $\Lambda(\mathsf A_{ik}+L_iL_k)-h\big[\mathsf B_{ik}+\sum_{r,m}\mathsf T^M_{ikm}r_{r,m}-\beta\mathsf M_{ik}-w_X\sum_j\mathsf T_{ijk}\chi_j-w_S\sum_j\mathsf T_{ijk}\varsigma_j\big]$ |
| $\partial\mathcal R^n_i/\partial\chi_k$ | $+h\,w_X\sum_j\mathsf T_{ikj}\,n_j$ (similarly $\varsigma$ with $w_S$) |
| $\partial\mathcal R^n_i/\partial d_{i',k}$ | $-h\lambda_{i'}\mathsf M_{ik}$ |
| $\partial\mathcal R^n_i/\partial\bar z_{r,l}$ (kinetics–PDE) | $-h\sum_{k,m}\mathsf T^M_{ikm}\,n_k\,\mathcal R_r'(z_{r,m})\,\mathcal I^M_{ml}$ |
| $\partial\mathcal R^\chi_i/\partial n_k$ | $-h\big[\tfrac{\gamma_X}{\nu}\Phi_X\mathsf M_{ik}-\Phi_X\sum_j\mathsf T_{ijk}\chi_j\big]$ |
| $\partial\mathcal R^\chi_i/\partial\chi_k$ | $\mathsf A_{ik}+L_iL_k+h\big[\lambda_X\mathsf M_{ik}+\Phi_X\sum_j\mathsf T_{ijk}n_j\big]$ |
| PDE–kinetics | $-h\,\tfrac{P_{\rm fis,0}\eta\psi_f(x)}{V}\,\mathsf M_{lk}$ (for $n_k$), $-h\,\tfrac{P_0\eta\psi_{\rm dh}(x)}{V}\,\mathsf M_{lk}$ (for $h_{j,k}$) |

The rank bounds of §6.3 are unchanged: kinetics–PDE $\le(N+1)n_{\rm obs}$, PDE–kinetics $\le(N+1)n_{\rm src}$. Compared with R, the diagonal $w_i\delta_{ik}$ is replaced by the (dense, $(N+1)^3$) tensors $\mathsf T$, $\mathsf T^M$ — negligible cost for the kinetics block. `t4_jacobian.py` verifies these formulas, including the padded non-polynomial term $\mathcal R_D=a_D\ln(z/z_0)$ with $M=2N+1$, against complex-step differentiation of an independent quadrature-based residual ($2\cdot10^{-16}$).

For recovery (5.3) no Jacobian is needed (post-processing).

### 6.3 Structure and preconditioning

Order the unknowns (kinetics block $K$, PDE block $P$). The Jacobian is the bordered matrix
$$\mathcal J=\begin{pmatrix}\mathcal J_{KK}&\mathcal J_{KP}\\ \mathcal J_{PK}&\mathcal J_{PP}\end{pmatrix},\quad
\operatorname{rank}\mathcal J_{KP}\le (N+1)\,n_{\rm obs},\quad \operatorname{rank}\mathcal J_{PK}\le(N+1)\,n_{\rm src},$$
with $n_{\rm obs}$ the number of observables and $n_{\rm src}$ the number of independent source profiles (fission shape, decay-heat shape; the heat source depends on the kinetics state only through $n$ and $\sum_jh_j$). Both bounds were confirmed on the test model of `t4_jacobian.py`.
$\mathcal J_{KK}$ is small and dense and can be factorised exactly. **Recommendation:** in the block-Jacobi preconditioner (T1 §4) treat $K$ as one extra block with its exact LU; the
Krylov method (GMRES in KINSOL) then handles the low-rank border. **Remark (not proved):** a rank-$r$ border is expected to add at most $O(r)$ outlying eigenvalues and hence $O(r)$ extra Krylov iterations relative to the PDE part alone; the border is strong when the prompt Doppler/void feedback is strong
($\|\mathcal J_{PK}\|$ large), so the iteration count should be monitored in L2b benchmarks. Alternatively eliminate $K$ by a Schur complement (cost $O((N+1)n_{\rm obs})$ PDE solves).

### 6.4 Scaling and initial guesses

* Row scaling by $E_{nn}=\Lambda$ as in (6.1) (variant R) and §6.2E (variant E, where $\Lambda$ multiplies the $n$-row); column scaling: $d_i\sim10^{-3}n$, $\iota,\chi\sim10^{-2}$, $h_j\sim a_j/\lambda_j$; give KINSOL `fscale`/`uscale` accordingly.
* Predictor for the first Newton iterate of a slab: $d_i$ continuous from the previous slab; $n$ from the quasi-static relation $n\approx(\sum\lambda_id_i+\Lambda q)/(\beta-\rho_{\rm pred})$ if $\rho_{\rm pred}<\beta$ (untested suggestion), which jumps directly across the prompt layer.
* Initialisation (steady state): $d_i=\beta_in_0/\lambda_i$; $\iota,\chi,\pi,\varsigma$ at their equilibria for the nominal $\Phi_X,\Phi_S$ (Prop. 4.1); $h_j=a_jn_0/\lambda_j$ or §3.5; $\rho_{\rm ext}(0)$ from the criticality condition $\rho(0)=0$ (or $-\Lambda q/n_0$).
* A supercritical slab has the singular step sizes of §5.3; the Newton line search should detect $\mathcal J$ near-singularity and shrink $h$ rather than damp the update.

---

## 7. Verification problems and results

All scripts print PASS/FAIL lines and exit non-zero on failure. Environment: `python3 -m venv /tmp/t4venv && /tmp/t4venv/bin/pip install sympy mpmath numpy scipy`, then `/tmp/t4venv/bin/python docs/theory/checks/<script>`.
All use the illustrative six-group set (Keepin-type thermal-U-235 $\beta_i=(2.15,14.24,12.74,25.68,7.48,2.73)\cdot10^{-4}$, $\lambda_i=(0.0124,0.0305,0.111,0.301,1.14,3.01)\,\mathrm{s}^{-1}$; Keepin 1965; the numbers are commonly reproduced and were not checked against the source here, so they are illustrative test data only).

| script | verifies | result |
|---|---|---|
| `t4_dg_amplification.py` | DG(N) $\equiv R_{N,N+1}$ symbolically ($N\le6$), error constant, $zR\to(-1)^{N+1}(N+1)$, A-/L-stability ($N\le10$), Radau identity ($N\le8$), positivity table, absolute monotonicity, real poles | all PASS (64 checks) |
| `t4_pke_dg.py` | inhour; step-reactivity vs 40-digit matrix exponential, slab-end order $2N+1$; ramp vs Radau reference; $\Lambda\to0$ rate $O(\Lambda)$, prompt jump, leading error constant; feedback order for variants R/G/C; stiff-regime orders; singular steps at real poles | all PASS |
| `t4_positivity.py` | $N=0$ criterion; scram scans for $N\le3$; Metzler counterexample; Bernstein detection; bisection; degree reduction; log transform (negative result) | all PASS |
| `t4_jacobian.py` | analytic Jacobian blocks of §6.2 vs complex-step (kinetics–kinetics, kinetics–PDE, PDE–kinetics, PDE–PDE); border ranks | PASS ($10^{-16}$) |
| `t4_galerkin.py` (about 4 min) | exact Galerkin (variant E): non-stiff orders $2N+1$; stiff ramp: slab-end $n$ only $N+1$, $d_i$ and recovered $n$ (5.3) keep $2N+1$; $\theta$-feedback; realistic-$\Lambda$ ($2\cdot10^{-5}$ s) comparison of $u(1^-)$ vs recovery and the selection criterion; padded interpolation of $\sqrt{\cdot}$ Doppler term (CGL $M=N+1$ capped, $M=2N+1$ and Gauss/Radau $N+1$ give $2N+1$); defect moments behind Prop. 5.5 for $N\le8$ | all PASS |
| `t4_poisons_decayheat.py` | Xe equilibrium/saturation, peak time and existence criterion; I/Xe and Pm/Sm after shutdown vs closed form (geometric slabs, $N\le3$, rates $2.9/4.9/6.9$ in the number of slabs); NNLS decay-heat fit; $30$-group decay heat with 3-year irradiation and $10^{8}$ s cooling (error ratio $\ge16$ under 2× refinement); Bateman chain; coupled PKE + Doppler + I/Xe loop (stiffness ratio $1.5\cdot10^{7}$) vs Radau | all PASS |

`t4_lib.py` is the Python reference of the slab solve (variants R/G/C) used by all scripts; it is *not* the production implementation.

### Stated limits of the verification

* The reference solutions for nonlinear/ramp cases are an implicit RK code (Radau, rtol $10^{-13}$); orders above $\approx6$ cannot be resolved cleanly because the error hits round-off (hence 6.4–6.7 instead of 7 for $N=3$).
* Positivity thresholds ($-12\beta$, ...) are for the illustrative data set and $\Lambda=2\cdot10^{-5}$ s; they scale with $h(\beta-\rho)/\Lambda$ through $R_N$ (Prop. 5.10), but were measured only for the first slab after a step from equilibrium.
* Prop. 5.5 and Theorem 5.11 are proved; the measured stiff-limit orders of Observation 5.5a (d, theta, recovered n at 2N+1) are numerical only (the simple projection argument fails for bilinear terms).
* The coupled test uses a toy fuel-temperature model; real PDE coupling (arrowhead Jacobian, preconditioning) is for L2b.

---

## 8. Summary of recommendations and open decisions

1. **Variables:** $d_i=\Lambda c_i$ with $E_{nn}=\Lambda$ (regular as $\Lambda\to0$); poisons in reactivity units (4.3) with worth multipliers $w_X,w_S$; decay-heat groups as $h_j=H_j/P_0$.
2. **Time scheme for the kinetics block (binding, per #29):** exact Galerkin (variant E: exact integration, products projected by $\Pi_N$), non-polynomial feedback terms evaluated by padded interpolation $\Pi_N\mathcal I_M$ with $M\ge2N+1$ CGL nodes, and slab-end recovery of the algebraic amplitude $n$ by (5.3); nothing that propagates uses the unrecovered $n$. Orders: $2N+1$ for $d_i$, $\theta$ and recovered $n$. Right-Radau (variant R) is the compared alternative; CGL-interpolated collocation of the whole right-hand side is rejected (capped at $2\lfloor N/2\rfloor+2$, Prop. 5.5).
3. **Slab control:** accuracy-based $h$; additionally guard the step by the growth rate (see below, §5.3) and apply positivity detection (Bernstein) plus bisection (§5.6). The step guard applies to all $N$ and uses the largest real growth rate of the coupled linearised system: $h\omega\le p_N/2$ for even $N$, $h\omega\le\mathsf z^*_N$ ($1.50/3.24/5.03/6.81$ for $N=1/3/5/7$) for odd $N$ (§5.3). *Open:* choice of $N$ — odd $N$ has no real pole but a smaller interior-positivity limit and the largest scalar undershoot; even $N$ has real poles.
4. **Decay heat:** line-oriented data file with loader/validator (§3.2); ship no ANS-5.1 numbers; the DCD option is an offline NNLS fit with non-negative coefficients. *Decision (lead):* the default data are public evaluated-library data delivered through #30 (the repository is MIT); ANSI/ANS-5.1 enters only through a user-supplied licensed file that is never committed. *Open:* the exact public data set and its term count (#30).
5. **Feedback interface:** observables $z_r$ as weighted averages with user-given weights; $\mathcal R_r$ with analytic derivatives; the heat-source shapes $\psi$ and direct-heating fractions $\eta$ as inputs. *Open:* source of weights and tables for the APR1400 model (L8).
6. **Jacobian/preconditioning:** analytic blocks (§6.2E, binding; §6.2 for the alternative R); kinetics as an exact-LU block in the block-Jacobi preconditioner; monitor GMRES iterations vs feedback strength.

---

## References

* D. L. Hetrick, *Dynamics of Nuclear Reactors*, University of Chicago Press, 1971.
* G. R. Keepin, *Physics of Nuclear Kinetics*, Addison-Wesley, 1965.
* K. O. Ott and R. J. Neuhold, *Introductory Nuclear Reactor Dynamics*, American Nuclear Society, 1985.
* ANSI/ANS-5.1-2014, *Decay Heat Power in Light Water Reactors*, American Nuclear Society (licensed; no data reproduced here).
* P. Lesaint and P.-A. Raviart, "On a finite element method for solving the neutron transport equation", in *Mathematical Aspects of Finite Elements in Partial Differential Equations*, Academic Press, 1974, pp. 89–123 (C. de Boor, ed.).
* E. Hairer and G. Wanner, *Solving Ordinary Differential Equations II. Stiff and Differential-Algebraic Problems*, 2nd ed., Springer, 1996 (Radau IIA, Padé approximants/order stars, stage order, DAEs).
* C. Bolley and M. Crouzeix, "Conservation de la positivité lors de la discrétisation des problèmes d'évolution paraboliques", RAIRO Anal. Numér. 12 (1978), no. 3, 237–245 (DOI 10.1051/m2an/1978120302371). Cited at statement level: unconditional positivity of a rational approximation forces order at most one.
* B. L. Ehle, "On Padé approximations to the exponential function and A-stable methods for the numerical solution of initial value problems", Research Report CSRR 2010, Department of Applied Analysis and Computer Science, University of Waterloo, 1969.
* G. Wanner, E. Hairer and S. P. Nørsett, "Order stars and stability theorems", BIT 18 (1978), 475–489.
* M. C. Delfour, W. Hager and F. Trochu, "Discontinuous Galerkin methods for ordinary differential equations", Math. Comp. 36 (1981), 455–473.
* K. Way and E. P. Wigner, "The rate of decay of fission products", Phys. Rev. 73 (1948), 1318–1330.

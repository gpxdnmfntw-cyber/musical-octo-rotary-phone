# 0018. Break flow: resolved open end and critical-flow junction; no prescribed-flux equality

Status: Accepted

Source: PLAN.md D18

## Context

Theory chapter T6 (PR #59) proposed two break models: the resolved choked flow of the half-Riemann problem at a pipe end, and a licensing-style flux $C_D\,G_c(p_0,h_0)$ (Moody, Henry–Fauske) applied as a one-sided cap on that flow, with a prescribed-flux equality left open (T6 §11 item 13). The independent assessment on PR #59 ("Independent assessment: break-flow model") found:

- The analyses to be reproduced (D10) take the break flow from a correlation evaluated at the state of an upstream **volume**. Read in the NRC safety evaluation of APR1400 Chapter 15 (ML18176A051): small-break long-term cooling (CELDA) uses Henry–Fauske for subcooled and Moody for saturated flow; the feedwater line break (CESEC-III) uses a "Henry-Fauske/Moody correlation"; the large break uses RELAP5/MOD3.3K with CONTEMPT4/MOD5 (CAREM, a best-estimate-plus-uncertainty method). All but the double-ended large break discharge through an area much smaller than the upstream flow area.
- A boundary condition cannot make a resolved pipe deliver more than its own choked flow. With a one-velocity model and fast relaxation (relaxation time $10^{-6}$ s), a prescribed flux 5–50 % above the natural break flux has a root for 0.7–6 ms and then none; the exit state drains to the natural choked state (toy equation of state, script in the assessment). The equality row also has a pivot that vanishes as the prescribed flux approaches the sonic flux.
- Which of the two fluxes is larger depends on the relaxation closures. IF97, 7–15.5 MPa: Moody/HEM = 1.10–1.56, Henry–Fauske/HEM = 1.02–1.79 (liquid stagnation); homogeneous frozen/HEM = 1.06–3.8; Moody/homogeneous frozen = 0.38–1.19. A fully relaxed resolved model delivers about the HEM flux, a frozen one more than Moody at low quality.
- The two correlations do not join at $h_0=h_f(p_0)$: Henry–Fauske/Moody = 1.12–1.22 for saturated liquid at 7–15.5 MPa.

## Decision

1. **Two break elements, chosen explicitly in the input. There is no cap on a half-Riemann flux and no prescribed-flux equality.**
2. **Open end** (pipe end open to a reservoir): the half-Riemann boundary of T6 §6.4. Choking results from the resolved equations. The only break-specific input is a discharge coefficient on the area. This is the best-estimate model for a full-area pipe break.
3. **Critical-flow junction** (break, relief valve or ruptured tube with its own area $A_b$ between a volume node $J$ and a reservoir or node $R$): a junction component without pipe unknowns. One unknown per component and time node, the mass flux $g$ on $A_b$ (positive from $J$ to $R$), and one row
   $$\operatorname{mid}\Big(g+C_DG_c(Y_R),\ \ \frac{\hat v\,g\lvert g\rvert}{2C_D^2}-(p_J-p_R),\ \ g-C_DG_c(Y_J)\Big)=0,$$
   with $\hat v$ the mixture specific volume of the donor node and $G_c$ evaluated at the node state (a stagnation state: nodes store no momentum). Its solution is $g=\operatorname{clamp}\big(g_{\rm orifice},-C_DG_c(Y_R),\,C_DG_c(Y_J)\big)$. The node balances receive $-A_b\,y_k\,g$ (mass) and $-A_b\,y_k\,g\,h_k$ (energy) with the donor's phase mass fractions $y_k$ and enthalpies $h_k$.
4. $G_c(p_0,h_0)$ and $C_D$ are data of the case: a Chebyshev series (D15) generated offline with recorded provenance. The stored surface must be continuous in $(p_0,h_0)$; the rule that joins the subcooled and saturated models is taken from the reproduced code, or documented as an assumption (D10).
5. A pipe-end break that must reproduce a correlation flow is modelled as pipe end → volume node → critical-flow junction. The flow is then $C_DA_bG_c(Y_J)$ and at most what the pipe delivers; the node pressure adjusts. Whether the sonic cap of a feeding port is active is reported (D16: reported, not used to reject).

## Alternatives considered

- **Resolved choking only.** Cannot represent an orifice smaller than the pipe, and does not use the discharge model that the reproduced analyses prescribe.
- **Cap** $\min(\dot m_{\rm Riemann},C_DAG_c)$ on the half-Riemann flux (T6 §6.6 as pushed). Well posed, but the correlation is evaluated at a pipe trace that is not a stagnation state, the pivot of the capped branch vanishes as $C_DG_c$ approaches the sonic flux, and it adds an unknown to a port that already has $2n$.
- **Prescribed-flux equality.** No solution where the prescribed flux exceeds the flux the pipe delivers; not sustainable with relaxation; singular at equality; needs a separate rule when unchoked or reversed.
- **Replacement of the outflow by the correlation flux when a choking test is met** (as in system codes with coarse momentum cells). In an implicit residual this is the equality with a switch; same objections.

## Consequences

- T6 §6.6 is rewritten: Definition 6.7(iv) and Proposition 6.8 are replaced by the critical-flow junction; decision 4 and §11 item 13 are updated; §8 lists the component.
- In the choked branch $\partial r/\partial g=1$ whatever $C_D$; at zero flow the row is closed by the node storage (T6 Prop 3.7(c)). The row is piecewise smooth with kinks at the two transitions, the same class as the sonic caps (T6 §11 item 11).
- The scale of the three arguments of $\operatorname{mid}$ does not change the root; it is set by the solver scaling decision, not chosen by hand.
- Validation gates with break flow (Edwards–O'Brien, Marviken) run both elements. The ratio of the resolved flux to $C_DG_c$ is a result of the gate.
- Open: the correlation for a node that contains non-condensable gas; the phase split of the discharged flow where the reproduced code prescribes one (for example saturated liquid only); the critical-flow model and discharge coefficients of the large-break method (topical report APR1400-F-A-TR-12004, not read).

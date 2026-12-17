# 0004. Water/steam EOS: IAPWS-IF97 Chebyshev surrogates

Status: Accepted

Source: PLAN.md D4

## Context

The water and steam phases need equations of state that are valid in metastable states as well as stable ones, and that provide exact derivatives for the Newton Jacobian (ADR 0002).

## Decision

- Represent IAPWS-IF97 by Chebyshev surrogates, applied phase by phase and extended into metastable states.
- Two candidate formulations sit behind one interface, and the benchmark decides between them:
  - (A) $s(\rho,e)$;
  - (B) $f(\rho,T)$, with an inner Newton iteration for $T$.
- All Jacobian entries come from exact coefficient derivatives.
- Non-condensable gases use the ideal gas law, with per-species $c_v$ fits.

## Alternatives considered

- Candidate (A) $s(\rho,e)$ versus candidate (B) $f(\rho,T)$. The choice is made by benchmark (PLAN.md D4, §4, layer L2).
- Other alternatives: not recorded in PLAN.md.

## Consequences

- Layer L2 gate: error against reference IF97, thermodynamic consistency, and the benchmark result that selects the formulation.
- Theory chapter T3 covers thermodynamic consistency, concavity (stability) conditions, metastable extension, derivative error propagation and Jacobians for both candidates.
- Reference data and error figures are to be measured in L2; none are recorded here.

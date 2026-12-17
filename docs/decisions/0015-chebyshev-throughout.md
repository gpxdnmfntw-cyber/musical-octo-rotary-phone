# 0015. Representation: Chebyshev throughout

Status: Accepted

Source: PLAN.md D15

## Context

The basis decision (ADR 0003) fixes Chebyshev polynomials for the DG unknowns. The other polynomial data of the code (traces, geometry, EOS surrogates, conduction, kinetics) and the evaluation of nonlinear terms also need one representation, so that data can be exchanged between modules without conversions (PLAN.md D15).

## Decision

- Every stored or exchanged polynomial (DG unknowns, traces, geometry, EOS surrogates, conduction, kinetics) is a Chebyshev series.
- Nonlinear terms are evaluated only at (padded) CGL nodes and returned through DCT-I and the projection Π_N.
- Other bases (the Legendre test space, Bernstein bounds, basis conversions) exist only as internal operators of `stdg::cheb`, never as data.
- **Exception (D25, ADR 0025).** In elements switched to the subcell fallback of D6, the finite-volume rows and the faces between a finite-volume and a DG element evaluate the flux at subcell averages. The averages are obtained from the stored Chebyshev series by the exact subcell-average operator of `stdg::cheb` (`stdg/cheb/subcell.hpp`) and are internal to the residual. Stored and exchanged data remain Chebyshev series. There is no other exception.
- Element state and exchanged data use the typed `stdg::cheb::typed` coefficient and nodal types, which never convert implicitly (CONTRIBUTING.md).
- The rule is enforced by `tools/ci/check_chebyshev_only.py` in CI, by the pull request checklist and in every reviewer brief. An allowlist entry needs a written justification and lead approval.

## Alternatives considered

Not recorded in PLAN.md.

## Consequences

- Local basis conversions, Vandermonde matrices and quadrature code are not written outside `stdg::cheb`; a missing operator is added there.
- Every module that stores polynomial data depends on `stdg::cheb`.
- The CI job `chebyshev-only` fails a pull request that violates the rule.

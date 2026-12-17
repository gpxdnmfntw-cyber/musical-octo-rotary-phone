# 0060. Subcell rows of the system slab: no Newton-path extension, and what the fallback claims

Status: Accepted

Source: issue #91 (decision request 6 of PR #148), ADR 0025 §2

Summary: **Confirmed: the subcell rows of `SystemSlab` have no extension like ρ₀; an inadmissible iterate is a recoverable failure of the residual (D19).** The ρ₀ of D25 serves Props. 5.5 to 5.7 of the L1-D note, which are statements about Rusanov rows of single-phase Euler; the rows of the system slab use the law's own fluctuations, for which no such statement exists. The fallback of the system slab is therefore described as first order and checked a posteriori, not as positivity preserving. An extension is asked for only if, after ADR 0054, all-FV solves still fail on inadmissible iterates. ADR 0060.

## Context

- ADR 0025 §2: ρ₀ = u^(1/3) U_ρ for the Euler extension of L1-D note §5.4, "for a BN phase, of Aα_kρ_k divided by Aα_k"; "the Euler fallback in C++ implements Decision 2 from its first version". The extension makes the residual defined for every real state, so that the unconditional positivity of exact solutions (Prop. 5.5, an M-matrix argument that needs the Rusanov speed λ ≥ |u|) can be used; Prop. 5.6 is for the γ-law gas.
- PR #148: `SystemSlab::fv_rows` evaluates `law.fluctuations` between subcell values, for `EulerLaw` and for `bn::law` alike, with the dissipation kind of the law (default Roe type). A subcell value with status `invalid` throws `InadmissibleState`. There is no extension for either law.
- ADR 0027 §1: `max_speed` of the BN law is not an upper bound for n ≥ 3 with Dalton forces; the `rusanov` kind is documented as not covered there and is not well-balanced (rest-state residual 6 to 19).
- Every Newton failure reported in `docs/gates/L3.md` (findings 3 to 5, the near-pure interface) was measured with the scaling defect of ADR 0054.

## Decision

1. **No extension** for the subcell rows of the system slab, for BN and for `EulerLaw`. Inadmissible iterates are recoverable failures (D19, D24), and the recovery order is that of ADR 0055.
2. Reasons: there is no proposition that an extension would serve (no M-matrix statement for path-conservative rows with Roe-type dissipation; α₀ is obtained by cancellation; the lock weight and the EOS status have no extension); and regularizing α would act on the quantity whose resolution floor α_min is a declared model input (ADR 0019 §4).
3. **Claims.** For the subcell rows of the system slab the documents claim: first order, the conservation identity (L1-D Prop. 5.3 for systems), admissibility of every accepted candidate by check (D19). They do not claim positivity preservation; L1-D Props. 5.5 to 5.7 are cited only for the scalar and the Rusanov-Euler rows they are proved for.
4. **ADR 0025 §2 is read as:** ρ₀ is the floor of an Euler fallback that uses the extension of note §5.4. The system slab does not use it. The sentence on the first C++ version is withdrawn for `SystemSlab`.
5. **Measurement that would reopen this.** After ADR 0054, PR #148 reports for its interface and shock cases the number of all-FV solves that failed and how many of them ended on an inadmissible iterate. If that number is not zero in an accepted march, the theory track is asked for the BN counterpart of Prop. 5.5 (phase masses with a Rusanov kind whose speed bounds the spectrum, issue #141) before any extension is designed.

## Alternatives considered

- **Port ρ₀ to the BN phase densities now.** Rejected: without Prop. 5.5 for these rows it regularizes without a guarantee, and it does not cover α.
- **Rusanov rows for the fallback, to inherit Prop. 5.5.** Not adopted now: for BN the speed is not a bound with Dalton forces and the kind is not well-balanced (ADR 0027 §1).

## Consequences

- **PR #148:** wording of Decision 3 in `docs/dg-systems.md` §3a and `docs/gates/L3.md` (S3); the count of Decision 5.
- Issue #141: the BN counterpart of Prop. 5.5 as an open theory item, conditional on Decision 5.

# 0014. Mathematics track: theory manual alongside the code

Status: Accepted

Source: PLAN.md §3b

## Context

The theory manual in `docs/theory/` is the mathematical reference that the code is reviewed against. It is written ahead of, or alongside, the layer that implements each result (PLAN.md §3b).

## Decision

- Maintain the theory manual as chapters T1–T6 in `docs/theory/`, each covering the topic and layers listed in PLAN.md §3b.
- Each chapter contains: assumptions, governing equations, discrete formulation, propositions with proofs (or clearly labelled proof sketches or conjectures), implementation consequences (exact formulas, Jacobian structure, test cases), and verified references.
- Results are labelled Definition, Proposition (proved here), Proposition (cited), Conjecture or Remark. Every result that is not original carries a verified reference (`docs/theory/README.md`).
- Derivations are checked by scripts in `docs/theory/checks/`, written in Python with SymPy and NumPy. These are not part of the C++ build.
- Every chapter receives an adversarial mathematical review before merge.

## Alternatives considered

Not recorded in PLAN.md.

## Consequences

- Chapters T1 and T2 are needed by layers L0-D and L1 (T1) and by L1, L3 and L4 (T2). The remaining chapters are needed by the layers listed in PLAN.md §3b.
- Citations must be real and checked. Citations are never fabricated (CONTRIBUTING.md code rules).
- The theory manual is a reference for code review, so code and theory must be kept consistent.

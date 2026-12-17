## Work package

Closes #<issue>  · Layer: L? · WP: L?-?

Risk class: R? <!-- R0 records/reports/CI scripts, R1 new leaf module/tests/tools/data/theory, R2 change to an existing shared header or a D-rule exception (D41) -->

Depends on: none <!-- or "Depends on #n" for each unmerged branch this one contains; then keep it a draft -->

## Summary

<!-- What was implemented; key mathematical/implementation choices. -->

## Interfaces added or changed

<!-- Public headers, function signatures, data layouts other WPs rely on. -->

## Verification evidence

<!-- Tests added, measured convergence orders / error norms, tolerances and why. Paste numbers. -->

## Decisions requested

<!-- "None", or each question with the link to its `## Ruling requested` comment. Rulings come before the code (D41). -->

## Preflight

<!-- Paste the table printed by tools/ci/preflight.py --body <this description>; answer every NOTE row here. -->

## Deviations from PLAN.md / open issues

<!-- Anything that differs from the agreed design, known limitations, follow-ups. -->

## Checklist

- [ ] Builds warning-free with GCC 13 and Clang 18 (`-Werror`)
- [ ] All CTest tests pass locally
- [ ] The check `CI ok` is green on the head of this PR (CI of record, D42)
- [ ] Only files owned by this WP were modified
- [ ] References cited are real and checked
- [ ] Chebyshev throughout (PLAN.md D15): every stored/exchanged polynomial is a Chebyshev series built with `stdg::cheb`; nonlinear terms are evaluated only at (padded) CGL nodes; no local basis conversions; `tools/ci/check_chebyshev_only.py` passes
- [ ] README.md updated if this PR adds a module, document, dependency or build option, or changes layer status (CI enforces the presence of entries; the reviewer checks their accuracy)

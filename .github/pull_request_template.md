## Work package

Closes #<issue>  · Layer: L? · WP: L?-?

## Summary

<!-- What was implemented; key mathematical/implementation choices. -->

## Interfaces added or changed

<!-- Public headers, function signatures, data layouts other WPs rely on. -->

## Verification evidence

<!-- Tests added, measured convergence orders / error norms, tolerances and why. Paste numbers. -->

## Deviations from PLAN.md / open issues

<!-- Anything that differs from the agreed design, known limitations, follow-ups. -->

## Checklist

- [ ] Builds warning-free with GCC 13 and Clang 18 (`-Werror`)
- [ ] All CTest tests pass locally
- [ ] `tools/ci/local_ci.sh` passes on the exact merge result and its summary is posted on this PR (CI of record)
- [ ] Only files owned by this WP were modified
- [ ] References cited are real and checked
- [ ] Chebyshev throughout (PLAN.md D15): every stored/exchanged polynomial is a Chebyshev series built with `stdg::cheb`; nonlinear terms are evaluated only at (padded) CGL nodes; no local basis conversions; `tools/ci/check_chebyshev_only.py` passes
- [ ] README.md updated if this PR adds a module, document, dependency or build option, or changes layer status (CI enforces the presence of entries; the reviewer checks their accuracy)

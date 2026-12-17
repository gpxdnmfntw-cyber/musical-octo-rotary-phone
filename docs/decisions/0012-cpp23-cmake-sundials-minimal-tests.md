# 0012. Language and build: C++23, CMake, SUNDIALS, own test harness

Status: Accepted

Source: PLAN.md D12

## Context

The code is a numerical research code with one approved third-party numerical library (PLAN.md D12, CONTRIBUTING.md code rules).

## Decision

- Use C++23, built with GCC 13 or Clang 18.
- Require CMake 3.25 or newer.
- SUNDIALS (latest release, pinned at the first build) is the only third-party dependency.
- Use a project-owned minimal test harness, registered with CTest.
- Standard library only, apart from SUNDIALS (CONTRIBUTING.md).

## Alternatives considered

Not recorded in PLAN.md.

## Consequences

- Continuous integration builds and tests with `g++-13` and `clang++-18`, with `-Werror` (CONTRIBUTING.md).
- SUNDIALS is pinned at the first build. Until its integration is in place, the build has no third-party dependency.
- Tests use `tests/test_util.hpp` and are registered with the `stdg_add_test` helper.

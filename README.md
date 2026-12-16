# stdg: space-time Chebyshev DG system code for area-averaged n-phase Baer–Nunziato flow

stdg is a research code for simulating area-averaged (quasi-1D, along a pipe centerline) n-phase Baer–Nunziato two-phase flow, with liquid water, steam and non-condensable gases as separate phases. It uses implicit space-time discontinuous Galerkin discretisations on Chebyshev bases, coupled to reactor kinetics and heat structures, and targets the reproduction of APR1400 Design Control Document (DCD) analyses, layer by layer.

## Status

Early development. The project is at layer **L0** (Chebyshev algebra, centerline geometry, SUNDIALS/KINSOL integration and an implicit space-time DG test for Burgers' equation). No physics solver exists yet. See [PLAN.md](PLAN.md) for the agreed design, the layered roadmap and the gate criteria.

## Repository layout

| Path | Contents |
|---|---|
| `include/stdg/` | Header-only core library (`core.hpp` present; further modules planned) |
| `tests/` | Test harness (`test_util.hpp`) and per-module test directories (`tests/core/` present) |
| `docs/theory/` | Mathematics track: theory manual, chapters T1–T6 (README present; chapters planned) |
| `docs/decisions/` | Architecture decision records (ADRs), see its [index](docs/decisions/README.md) |
| `.github/` | CI workflow (GCC 13 and Clang 18) and pull request template |
| `CMakeLists.txt` | Top-level build; picks up modules automatically |
| `PLAN.md`, `CONTRIBUTING.md` | Design decisions and development workflow |

Planned, not yet present:

- `src/<module>/`: compiled modules, each with its own `CMakeLists.txt` (planned; discovered automatically by the top-level build).
- `cmake/Sundials.cmake`: SUNDIALS integration defining `stdg::sundials` (planned; included optionally by the top-level build).
- `docs/gates/`: per-layer verification reports `Lx.md` (planned; see PLAN.md §3).
- `docs/theory/checks/`: Python/SymPy/NumPy scripts that check theory derivations, outside the C++ build (planned; see PLAN.md §3b).

## Build and test

Requirements:

- A C++23 compiler. GCC 13 and Clang 18 are the tested compilers.
- CMake 3.25 or newer.
- Ninja (used by the commands below).
- SUNDIALS is the only planned third-party dependency. It will be fetched automatically once integrated; until then the build has no third-party dependencies.

```sh
cmake -S . -B build -G Ninja && cmake --build build && ctest --test-dir build --output-on-failure
```

The default configuration treats warnings as errors (`STDG_WERROR=ON`). To use a specific compiler, pass `-DCMAKE_CXX_COMPILER=g++-13` or `-DCMAKE_CXX_COMPILER=clang++-18` to the configure step.

## Documentation

- [PLAN.md](PLAN.md): agreed design decisions (D1–D13), governing equations, layered roadmap, mathematics track and open benchmark items.
- [CONTRIBUTING.md](CONTRIBUTING.md): issue, branch, pull request, CI and gate workflow, and code rules.
- [docs/theory/](docs/theory/): theory manual, the mathematical reference that the code is reviewed against.
- [docs/decisions/](docs/decisions/): architecture decision records, one per decision in PLAN.md §1 plus the mathematics track.

## Licence

MIT, see [LICENSE](LICENSE). Bundled data must be public and MIT-compatible; see [CONTRIBUTING.md](CONTRIBUTING.md).

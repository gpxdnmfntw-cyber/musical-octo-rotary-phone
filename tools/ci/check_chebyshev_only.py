#!/usr/bin/env python3
"""Chebyshev-only conformance check (design decision: Chebyshev throughout).

Fails if production C++ code refers to a non-Chebyshev polynomial basis or node family
outside the allowlist. Other bases may exist only as internal operators of stdg::cheb.
Usage: python3 tools/ci/check_chebyshev_only.py [repo_root]
"""
import pathlib
import re
import sys

ROOT = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()
SCAN_DIRS = ["include", "src", "tools"]
EXTS = {".hpp", ".h", ".cpp", ".cc", ".cxx"}

# Forbidden basis / node vocabulary (case-insensitive).
FORBIDDEN = re.compile(
    r"\b(legendre|lagrange|radau|bernstein|hermite|b-?spline|spline|monomial|"
    r"gauss[-_ ]?(legendre|lobatto|radau)|newton[-_ ]cotes|vandermonde|power[-_ ]basis)\b",
    re.IGNORECASE,
)

# Allowlist: (path glob, line regex or None for whole file, justification).
ALLOW = [
    ("include/stdg/cheb/*", None,
     "stdg::cheb may use other bases internally (Legendre test basis for lifting/L2 projection, conversions)."),
    ("*", re.compile(r"legendre transform", re.IGNORECASE),
     "Thermodynamic Legendre transform (g(p,T) -> f(rho,T)), not a polynomial basis."),
    ("*", re.compile(r"\(legendre\) projection|legendre-test lifting", re.IGNORECASE),
     "Names the unweighted L2 projection / Legendre test space provided by stdg::cheb (projection.hpp, lifting.hpp); data stays Chebyshev."),
    ("*", re.compile(r"vandermonde.*\bT_[a-z0-9]", re.IGNORECASE),
     "Chebyshev Vandermonde (CGL values of T_n), not a monomial Vandermonde."),
    ("*", re.compile(r"cheb::(bernstein_bounds|chebyshev_to_bernstein)|stdg/cheb/bernstein\.hpp"),
     "Names the Chebyshev -> Bernstein enclosure operator of stdg::cheb (bernstein.hpp), "
     "used as an a-posteriori positivity bound of a Chebyshev series; data stays Chebyshev."),
]


def allowed(rel: str, line: str) -> bool:
    for pattern, line_re, _ in ALLOW:
        if pathlib.PurePosixPath(rel).match(pattern):
            if line_re is None or line_re.search(line):
                return True
    return False


def main() -> int:
    violations = []
    for d in SCAN_DIRS:
        base = ROOT / d
        if not base.exists():
            continue
        for path in sorted(base.rglob("*")):
            if path.suffix not in EXTS or not path.is_file():
                continue
            rel = path.relative_to(ROOT).as_posix()
            for n, line in enumerate(path.read_text(errors="replace").splitlines(), 1):
                if FORBIDDEN.search(line) and not allowed(rel, line):
                    violations.append(f"{rel}:{n}: {line.strip()}")
    if violations:
        print("Chebyshev-only check FAILED. Non-Chebyshev basis/node references outside the allowlist:")
        print("\n".join(violations))
        print("\nUse stdg::cheb, or justify an allowlist entry in tools/ci/check_chebyshev_only.py.")
        return 1
    print("Chebyshev-only check passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

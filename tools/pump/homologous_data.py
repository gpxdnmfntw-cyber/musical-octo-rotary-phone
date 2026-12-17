#!/usr/bin/env python3
"""Tools for a user-supplied homologous pump table (WP-PUMP; D30, D31; data/pump/README.md).

Usage:
    python3 tools/pump/homologous_data.py sha256 FILE [--check HEX]
    python3 tools/pump/homologous_data.py normalize FILE
    python3 tools/pump/homologous_data.py fit FILE [--degree K]

sha256     SHA-256 of the normalized file (below). With --check, exits 1 on a mismatch.
normalize  Prints the normalized file.
fit        The project's low-order trigonometric fit of the Suter curves W_H, W_B (needs
           numpy): least squares over the table points with W(pi/4) = 1/2 imposed, the
           coefficients rounded to three decimals and e_0 then recomputed so that the
           constraint still holds. Prints the coefficients, the residuals at the table
           points and the second-law admissibility minimum for a few rated efficiencies.
           This is how the synthetic test characteristic of tests/pump/pump_cases.hpp was
           made (D30 section 1.4: a low-order fit that does not reproduce the table).

The file format is that of stdg::pump::read_homologous_tables. The normalized form does not
depend on comments, provenance lines, blank lines, white space, line endings or the sign of
zero: the 16 octants in the order HAN HVN HAD HVD HAT HVT HAR HVR BAN BVN BAD BVD BAT BVT
BAR BVR, each as a line "octant NAME" followed by its points in ascending abscissa, one per
line, written "%.1f %.3f" (-0.0 written 0.0), LF line endings and a final newline.
"""

import hashlib
import math
import sys

ORDER = [q + f + m for q in "HB" for m in "NDTR" for f in "AV"]
SIGNS = {"N": (1, 1), "D": (1, -1), "T": (-1, -1), "R": (-1, 1)}


def parse(text: str) -> dict:
    octants: dict = {}
    cur = None
    for ln, raw in enumerate(text.splitlines(), 1):
        line = raw.split("#", 1)[0].split()
        if not line or line[0] == "provenance":
            continue
        if line[0] == "octant":
            if len(line) != 2 or line[1] not in ORDER or line[1] in octants:
                sys.exit(f"line {ln}: bad or repeated octant")
            cur = octants.setdefault(line[1], [])
            continue
        if cur is None or len(line) != 2:
            sys.exit(f"line {ln}: expected 'x y' after an octant line")
        cur.append((float(line[0]), float(line[1])))
    missing = [n for n in ORDER if n not in octants]
    if missing:
        sys.exit("missing octants: " + " ".join(missing))
    return {k: sorted(v) for k, v in octants.items()}


def normalize(text: str) -> str:
    octants = parse(text)
    out = []
    for name in ORDER:
        out.append(f"octant {name}")
        out += [f"{x + 0.0:.1f} {y + 0.0:.3f}" for x, y in octants[name]]
    return "\n".join(out) + "\n"


def suter_points(octants: dict, q: str) -> list:
    """(theta, W) of every table entry of quantity q ('H' or 'B')."""
    pts = []
    for m in "NDTR":
        for f in "AV":
            sa, sv = SIGNS[m]
            for x, y in octants[q + f + m]:
                a, v = (sa, x * sa) if f == "A" else (x * sv, sv)
                pts.append((math.atan2(v, a), y / (1 + x * x)))
    return pts


def low_order_fit(octants: dict, K: int) -> None:
    import numpy as np

    def basis(th):
        th = np.atleast_1d(th)
        cols = [np.ones_like(th)]
        for n in range(1, K + 1):
            cols += [np.cos(n * th), np.sin(n * th)]
        return np.stack(cols, 1)

    rated = basis(math.pi / 4)[0]
    curves = {}
    for q in "HB":
        P = np.array(suter_points(octants, q))
        A, b = basis(P[:, 0]), P[:, 1]
        n = A.shape[1]
        kkt = np.zeros((n + 1, n + 1))
        kkt[:n, :n] = A.T @ A
        kkt[:n, n] = kkt[n, :n] = rated
        x = np.linalg.solve(kkt, np.concatenate([A.T @ b, [0.5]]))[:n]
        x = np.round(x, 3)
        x[0] = 0.5 - rated[1:] @ x[1:]
        r = A @ x - b
        curves[q] = x
        cos = [x[0]] + [x[2 * k - 1] for k in range(1, K + 1)]
        sin = [x[2 * k] for k in range(1, K + 1)]
        print(f"W_{q}: e_0 = {x[0]!r}")
        print(f"     cos e_1..e_{K}: " + ", ".join(f"{c:.3f}" for c in cos[1:]))
        print(f"     sin o_1..o_{K}: " + ", ".join(f"{s:.3f}" for s in sin))
        print(f"     residual at the {len(b)} table points: max {np.abs(r).max():.3f}, "
              f"rms {math.sqrt((r**2).mean()):.3f}")
    th = np.linspace(-math.pi, math.pi, 4096, endpoint=False)
    WH, WB = basis(th) @ curves["H"], basis(th) @ curves["B"]
    for eta in (0.5, 0.6, 0.8, 0.9, 1.0):
        g = WB * np.cos(th) - eta * WH * np.sin(th)
        print(f"eta_R = {eta:.2f}: min(W_B cos - eta W_H sin) = {g.min():+.4f}")


def main() -> None:
    args = sys.argv[1:]
    if len(args) < 2 or args[0] not in ("sha256", "normalize", "fit"):
        sys.exit(__doc__)
    with open(args[1], encoding="utf-8") as f:
        text = f.read()
    if args[0] == "normalize":
        sys.stdout.write(normalize(text))
    elif args[0] == "sha256":
        h = hashlib.sha256(normalize(text).encode("ascii")).hexdigest()
        print(h)
        if len(args) == 4 and args[2] == "--check" and h != args[3].lower():
            sys.exit(f"SHA-256 mismatch: expected {args[3]}")
    else:
        K = int(args[3]) if len(args) == 4 and args[2] == "--degree" else 4
        low_order_fit(parse(text), K)


if __name__ == "__main__":
    main()

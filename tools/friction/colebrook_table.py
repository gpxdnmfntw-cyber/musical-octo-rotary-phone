#!/usr/bin/env python3
"""Reference values of the Colebrook equation (Darcy friction factor) for tests/euler.

Solves 1/sqrt(f) = -2 log10(r/3.71 + 2.51/(Re sqrt(f))) with mpmath at 50 significant digits
(bisection-free secant on x = 1/sqrt(f), checked by the residual) and prints C++ table rows
{Re, r, f}. Independent of the C++ solver (different variable, different arithmetic).
Owner: WP-FRIC (#85). Usage: python3 tools/friction/colebrook_table.py
"""
import mpmath as mp

mp.mp.dps = 50


def colebrook(Re, r):
    Re, r = mp.mpf(Re), mp.mpf(r)
    g = lambda x: x + 2 * mp.log10(r / mp.mpf("3.71") + mp.mpf("2.51") * x / Re)
    x = mp.findroot(g, mp.mpf(8))
    assert abs(g(x)) < mp.mpf(10) ** -45
    return 1 / x**2


if __name__ == "__main__":
    for Re in ["4e3", "1e4", "1e5", "1e6", "1e7", "1e8"]:
        for r in ["0", "1e-6", "1e-4", "1e-3", "1e-2", "5e-2"]:
            f = colebrook(Re, r)
            print(f"    {{{Re}, {r}, {mp.nstr(f, 17)}}},")

#!/usr/bin/env python3
"""Deviation of Churchill (1977) and of Churchill with the exact Colebrook asymptote from the
Colebrook equation (docs/friction.md, table 2.3). Owner: WP-FRIC (#85).

max |f/f_Colebrook - 1| over 3000 log-spaced Re in [Re_min, 1e8] for Re_min = 4000 and 1e4.
Usage: python3 tools/friction/deviation_table.py   (needs numpy)
"""
import numpy as np


def churchill(Re, r, At=None):
    if At is None:
        At = (2.457 * np.log(1 / ((7 / Re) ** 0.9 + 0.27 * r))) ** 16
    B = (37530 / Re) ** 16
    return 8 * ((8 / Re) ** 12 + (At + B) ** -1.5) ** (1 / 12)


def colebrook(Re, r):
    x = 1 / np.sqrt(churchill(Re, r))
    for _ in range(60):  # Newton on x = 1/sqrt(f), converged far before 60 steps
        g = x + 2 * np.log10(r / 3.71 + 2.51 * x / Re)
        dg = 1 + 2 / np.log(10) * (2.51 / Re) / (r / 3.71 + 2.51 * x / Re)
        x = x - g / dg
    return 1 / x**2


if __name__ == "__main__":
    print("r        Churchill>=4e3  Churchill>=1e4  Ch-Colebrook>=4e3  Ch-Colebrook>=1e4")
    for r in [0, 1e-6, 1e-4, 1e-3, 1e-2, 0.05]:
        row = []
        for lo in [4000, 1e4]:
            Re = np.logspace(np.log10(lo), 8, 3000)
            fc = colebrook(Re, r)
            row += [np.abs(churchill(Re, r) / fc - 1).max(),
                    np.abs(churchill(Re, r, At=(8 / fc) ** 8) / fc - 1).max()]
        print(f"{r:<8g} {row[0]:14.1e} {row[2]:15.1e} {row[1]:18.1e} {row[3]:18.1e}")

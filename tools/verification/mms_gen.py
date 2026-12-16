#!/usr/bin/env python3
"""Manufactured-solution (MMS) source generator for quasi-1D Euler (WP L1-V).

Model (area-averaged along a centerline, arc length s, see PLAN.md D1/D7):

    d_t(A rho)   + d_s(A rho u)                  = S_m
    d_t(A rho u) + d_s(A (rho u^2 + p)) - p A'   - A rho g_t(s)     = S_q
    d_t(A rho E) + d_s(A u (rho E + p))          - A rho u g_t(s)   = S_E

with rho E = rho e + rho u^2/2, stiffened-gas e(rho,p) = (p + gamma p_inf)/((gamma-1) rho) + q
(ideal gas: p_inf = q = 0) and g_t(s) = g . t(s) the gravity projection on the centerline
tangent. Curvature of the centerline does not enter the 1D momentum balance except through
g_t. The sources S are the residual of the manufactured fields; they are to be added to the
RIGHT-hand side of the discrete equations as written above.

Manufactured fields (xi = s/L, all constants are run-time parameters of the generated code):

    A(s)     = A0 (1 + aA sin(2 pi xi + 0.3))
    theta(s) = th0 + th1 cos(2 pi xi),  g_t(s) = -g sin(theta(s))
    rho      = rho0 (1 + ar sin(2 pi xi - wr t + 0.4))
    u        = u0   (1 + au cos(4 pi xi + wu t))
    p        = p0   (1 + ap cos(2 pi xi + wp t + 0.7))

Usage:
    mms_gen.py generate [--out PATH]      write include/stdg/verify/mms_generated.hpp
    mms_gen.py check [--dump EXE]         staleness check, symbolic residual check against an
                                          independent primitive-variable form, and (with --dump)
                                          comparison of the C++ code with 50-digit mpmath values.
"""
import argparse
import pathlib
import random
import subprocess
import sys

import sympy as sp
from sympy.printing.cxx import cxxcode

ROOT = pathlib.Path(__file__).resolve().parents[2]
HEADER = ROOT / "include/stdg/verify/mms_generated.hpp"

s, t = sp.symbols("s t", real=True)
PAR = ["L", "A0", "aA", "th0", "th1", "g", "rho0", "ar", "wr", "u0", "au", "wu", "p0", "ap", "wp"]
EOS = ["gamma", "pinf", "q"]
P = {n: sp.Symbol(n, real=True) for n in PAR + EOS}
pi_sym = sp.Symbol("pi_c", positive=True)  # numeric pi injected by the caller


def fields():
    xi = s / P["L"]
    two_pi = 2 * pi_sym
    A = P["A0"] * (1 + P["aA"] * sp.sin(two_pi * xi + sp.Rational(3, 10)))
    theta = P["th0"] + P["th1"] * sp.cos(two_pi * xi)
    gt = -P["g"] * sp.sin(theta)
    rho = P["rho0"] * (1 + P["ar"] * sp.sin(two_pi * xi - P["wr"] * t + sp.Rational(2, 5)))
    u = P["u0"] * (1 + P["au"] * sp.cos(2 * two_pi * xi + P["wu"] * t))
    p = P["p0"] * (1 + P["ap"] * sp.cos(two_pi * xi + P["wp"] * t + sp.Rational(7, 10)))
    return A, gt, rho, u, p


def rho_e(rho, p):
    return (p + P["gamma"] * P["pinf"]) / (P["gamma"] - 1) + rho * P["q"]


def sources():
    """Conservative-form residual of the manufactured fields."""
    A, gt, rho, u, p = fields()
    rE = rho_e(rho, p) + rho * u**2 / 2
    Sm = sp.diff(A * rho, t) + sp.diff(A * rho * u, s)
    Sq = (sp.diff(A * rho * u, t) + sp.diff(A * (rho * u**2 + p), s)
          - p * sp.diff(A, s) - A * rho * gt)
    SE = (sp.diff(A * rE, t) + sp.diff(A * u * (rE + p), s) - A * rho * u * gt)
    return Sm, Sq, SE


def sources_primitive_form():
    """Independent derivation in quasi-linear primitive form (different algebra path).

    With W = (rho, u, p) and e = e(rho, p):
      A (rho_t + u rho_s + rho u_s) + rho u A'                         = S_m
      A (rho u_t + rho u u_s + p_s) + u S_m - u*(...)  -> see below.
    We derive S_q and S_E from S_m via  S_q = u S_m + A (rho (u_t + u u_s) + p_s) - A rho g_t
    and S_E = (e + u^2/2) S_m + u (S_q - u S_m) + A*(rho De_t... ) computed from the internal
    energy equation  rho (e_t + u e_s) + p (u_s + u A'/A) .
    """
    A, gt, rho, u, p = fields()
    e = (p + P["gamma"] * P["pinf"]) / ((P["gamma"] - 1) * rho) + P["q"]
    Sm = A * (sp.diff(rho, t) + u * sp.diff(rho, s) + rho * sp.diff(u, s)) + rho * u * sp.diff(A, s)
    Sq = (u * Sm + A * (rho * (sp.diff(u, t) + u * sp.diff(u, s)) + sp.diff(p, s)) - A * rho * gt)
    # energy: S_E = (e + u^2/2) S_m + u (S_q - u S_m) + A [ rho (e_t + u e_s) + p (u_s + u A'/A) ]
    SE = ((e + u**2 / 2) * Sm + u * (Sq - u * Sm)
          + A * (rho * (sp.diff(e, t) + u * sp.diff(e, s)) + p * (sp.diff(u, s) + u * sp.diff(A, s) / A)))
    return Sm, Sq, SE


def emit_function(name, exprs, ret_names, extra_args="", with_t=True):
    syms = set()
    for e in exprs:
        syms |= e.free_symbols
    reps, red = sp.cse(exprs, symbols=sp.numbered_symbols("x"), optimizations="basic")
    lines = []
    used = {sy.name for sy in syms}
    for n in PAR:
        if n in used:
            lines.append(f"  const real {n} = P.{n};")
    for n in EOS:
        if n in used:
            lines.append(f"  const real {n} = eos.{n};")
    for sy, ex in reps:
        lines.append(f"  const real {sy} = {cxxcode(ex, standard='c++17')};")
    outs = ", ".join(cxxcode(r, standard="c++17") for r in red)
    body = "\n".join(lines)
    targ = ", real t" if with_t else ""
    ret = f"return {outs};" if ret_names == "real" else f"return {{{outs}}};"
    return (f"[[nodiscard]] inline {ret_names} {name}(const Params& P{extra_args}, real s{targ}) noexcept {{\n"
            f"  constexpr real pi_c = std::numbers::pi_v<real>;\n"
            f"  (void)pi_c;\n{body}\n  {ret}\n}}\n")


def generate_text():
    A, gt, rho, u, p = fields()
    Sm, Sq, SE = sources()
    parts = []
    parts.append("""#pragma once
// GENERATED by tools/verification/mms_gen.py -- DO NOT EDIT (WP L1-V).
// Manufactured solution and sources for quasi-1D Euler with area A(s), gravity projection
// g_t(s) and a stiffened-gas EOS (ideal gas: pinf = q = 0). See the generator for the model
// and the field definitions. Pure functions, standard library only.
// Sources S are to be added to the RIGHT-hand side of
//   d_t(A rho) + d_s(A rho u) = S_m
//   d_t(A rho u) + d_s(A (rho u^2 + p)) - p A' - A rho g_t = S_q
//   d_t(A rho E) + d_s(A u (rho E + p)) - A rho u g_t = S_E.

#include <cmath>
#include <numbers>

#include "stdg/core.hpp"

namespace stdg::verify::mms::gen {

/// Parameters of the manufactured fields (see mms_gen.py).
struct Params {
  real L, A0, aA, th0, th1, g, rho0, ar, wr, u0, au, wu, p0, ap, wp;
};
/// Stiffened-gas parameters entering the energy source (ideal gas: pinf = q = 0).
struct EosParams {
  real gamma, pinf, q;
};
struct Prim {
  real rho, u, p;
};
struct Source {
  real m, q, e;
};
""")
    parts.append(emit_function("area", [A], "real", "", with_t=False))
    parts.append(emit_function("darea", [sp.diff(A, s)], "real", "", with_t=False))
    parts.append(emit_function("gravity_tangent", [gt], "real", "", with_t=False))
    parts.append(emit_function("primitive", [rho, u, p], "Prim", ""))
    parts.append(emit_function("source", [Sm, Sq, SE], "Source", ", const EosParams& eos"))
    parts.append("}  // namespace stdg::verify::mms::gen\n")
    text = "\n".join(parts)
    return text


def sample_params(rng):
    return {
        "L": rng.uniform(0.5, 3), "A0": rng.uniform(0.2, 2), "aA": rng.uniform(0.05, 0.4),
        "th0": rng.uniform(-0.5, 0.5), "th1": rng.uniform(-0.5, 0.5), "g": rng.uniform(0, 10),
        "rho0": rng.uniform(0.5, 5), "ar": rng.uniform(0.01, 0.3), "wr": rng.uniform(-3, 3),
        "u0": rng.uniform(-30, 30), "au": rng.uniform(0.05, 0.4), "wu": rng.uniform(-3, 3),
        "p0": rng.uniform(1e4, 1e6), "ap": rng.uniform(0.01, 0.3), "wp": rng.uniform(-3, 3),
        "gamma": rng.uniform(1.1, 4.4), "pinf": rng.choice([0.0, rng.uniform(0, 5e5)]),
        "q": rng.choice([0.0, rng.uniform(-1e4, 1e4)]),
    }


def cmd_generate(out):
    out = pathlib.Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(generate_text())
    print(f"wrote {out}")


def cmd_check(dump):
    # 1. staleness
    fresh = generate_text()
    if not HEADER.exists() or HEADER.read_text() != fresh:
        print(f"FAIL: {HEADER} is stale; run tools/verification/mms_gen.py generate")
        return 1
    print("ok: generated header is up to date")
    # 2. symbolic residual = 0 between conservative-form and primitive-form derivations
    cons = sources()
    prim = sources_primitive_form()
    rng = random.Random(12345)
    worst = sp.Integer(0)
    for _ in range(8):
        vals = {P[k]: sp.Rational(v).limit_denominator(10**6) for k, v in sample_params(rng).items()}
        vals[pi_sym] = sp.pi
        vals[s] = sp.Rational(rng.randint(0, 1000), 1000) * vals[P["L"]]
        vals[t] = sp.Rational(rng.randint(0, 1000), 500)
        for c, q in zip(cons, prim):
            r = sp.N((c - q).subs(vals), 60)
            scale = sp.N(abs(c.subs(vals)), 60) + 1
            worst = max(worst, abs(r) / scale)
    print(f"max relative symbolic residual (conservative - primitive form, 60 digits) = {sp.N(worst, 3)}")
    if worst > sp.Float("1e-45", 60):
        print("FAIL: symbolic residual not zero")
        return 1
    # 3. C++ vs 50-digit evaluation of the sympy sources
    if dump:
        import mpmath
        mpmath.mp.dps = 50
        rows, lines = [], []
        for _ in range(40):
            d = sample_params(rng)
            sv = rng.uniform(0, d["L"])
            tv = rng.uniform(0, 2)
            rows.append((d, sv, tv))
            lines.append(" ".join(repr(d[k]) for k in PAR + EOS) + f" {sv!r} {tv!r}")
        res = subprocess.run([dump], input="\n".join(lines) + "\n", capture_output=True, text=True, check=True)
        out = [list(map(float, ln.split())) for ln in res.stdout.strip().splitlines()]
        worst_rel = 0.0
        for (d, sv, tv), got in zip(rows, out):
            vals = {P[k]: sp.Float(v, 50) for k, v in d.items()}
            vals[pi_sym] = sp.pi
            vals[s], vals[t] = sp.Float(sv, 50), sp.Float(tv, 50)
            for ex, g in zip(cons, got):
                ref = sp.N(ex.subs(vals), 50)
                rel = abs(float((g - ref) / (abs(ref) + 1e-30)))
                worst_rel = max(worst_rel, rel)
        print(f"max relative difference C++ (double) vs sympy (50 digits) = {worst_rel:.3e}")
        if worst_rel > 1e-9:
            print("FAIL: C++ sources differ from the symbolic sources")
            return 1
    print("PASS")
    return 0


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("generate")
    g.add_argument("--out", default=str(HEADER))
    c = sub.add_parser("check")
    c.add_argument("--dump", default=None)
    a = ap.parse_args()
    if a.cmd == "generate":
        cmd_generate(a.out)
        return 0
    return cmd_check(a.dump)


if __name__ == "__main__":
    sys.exit(main())

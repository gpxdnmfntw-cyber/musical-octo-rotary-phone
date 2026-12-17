#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Build, verify and write the IF97 Chebyshev surrogate tables of both candidates.

    python build_tables.py [--out data/eos] [--n-verify 3000] [--check]

Writes data/eos/if97_surrogate_A.txt (s(rho,e)) and if97_surrogate_B.txt (f(rho,T)) in the format of
docs/eos/table-format.md, and data/eos/build_report.txt. Exits nonzero if any structural check fails
(extension continuity/status/boundedness, blend-zone stability, file round trip, weight identities).
Accuracy against the T3 tolerance rows is reported per patch (`meets`); the degrees are the T3
section 11.4 minimal degrees (re-derived by convergence.py).

--check regenerates the tables in memory and compares them with the files on disk byte for byte,
except the checksum line and the run-dependent meta lines generator, created and command.
"""
from __future__ import annotations

import argparse
import datetime
import os
import pathlib
import platform
import subprocess
import sys

import numpy as np
import scipy
import sympy

import cheb
import layout as LY
import tablefile as TF
import verify as V
from model import INVALID

ROOT = pathlib.Path(__file__).resolve().parents[2]
T3_PATH = "docs/theory/T3-if97-surrogates.md"


def git(*args) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()


def provenance() -> dict:
    # the generator is identified by the last commit that changed tools/eos_fit (not HEAD, which
    # may be a merge commit; review of #72 N5)
    gen = git("log", "-1", "--format=%H", "--", "tools/eos_fit")
    dirty = git("status", "--porcelain", "--untracked-files=no", "--", "tools/eos_fit", "include/stdg/eos/if97", "src/eos", "tools/if97")
    if97 = git("log", "-1", "--format=%H", "--", "include/stdg/eos/if97", "src/eos", "tools/if97")
    t3 = git("log", "-1", "--format=%H", "--", T3_PATH)
    return dict(
        format_version=str(TF.FORMAT_VERSION),
        if97_release="IAPWS R7-97(2012), Revised Release on the IAPWS Industrial Formulation 1997",
        if97_implementation=f"include/stdg/eos/if97 + src/eos via tools/if97/if97_eval, commit {if97}",
        generator=f"tools/eos_fit commit {gen}{'-dirty' if dirty else ''}",
        command="python tools/eos_fit/build_tables.py " + " ".join(sys.argv[1:]),
        created=datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d"),
        python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__, sympy=sympy.__version__,
        license="MIT (generated data; IF97 equations from the IAPWS release, freely usable with citation)",
        spec=f"T3 chapter {T3_PATH}, commit {t3} (D2.5, D9.4, D10.1-D10.4, section 11.4)",
        sources=LY.SOURCES_TEXT, domain_liquid=LY.DOMAIN_TEXT["liquid"],
        domain_vapour=LY.DOMAIN_TEXT["vapour"],
        derivative_orders=("fit: potential values only at tensor CGL nodes (order 0, DCT-I); verification: "
                           "IF97 Helmholtz jets to order 3 (p, T, g order 1; c2, cv order 2; grad c2 order 3); "
                           "stored functions C3 (septic blend, order-3 extension)"),
        tolerances=("T3 section 7: |dT| <= 1 mK; |dp| <= 1e-6 rho c2; |dc2|/c2 <= 1e-4; |dcv|/cv <= 1e-4; "
                    "|dg| <= (s_v - s_l)(T) 0.35 mK / 2 with T clamped at 623.15 K between 623.15 K and T_c "
                    "(region-1/2 Delta s; issue #63); grad-c2 row 5e-2 provisional, reported only"),
        degrees="",
        geometry="",
    )


def geometry_text(phases) -> str:
    """Table-geometry and target choices (D16: reported) and the realised P10.3 theta per side."""
    th = []
    for ph in phases:
        for P in ph.patches:
            w_m, w_p = (float(np.polynomial.chebyshev.chebval(s, P.w)) for s in (-1, 1))
            th.append(f"{P.name} {P.w_gate[-1] / w_m:.3f}/{P.w_gate[1] / w_p:.3f} du={P.du:g}")
    return (f"build-time choices: DP_MARGIN {LY.DP_MARGIN / 1e6:g} MPa, DT_MARGIN {LY.DT_MARGIN:g} K (outward margins "
            f"of the patch boundaries), CURVE_DEG L={LY.CURVE_DEG['L']} V={LY.CURVE_DEG['V']} R={LY.CURVE_DEG['R']}, "
            f"boundary-curve fit window |u| <= {LY.FIT_WINDOW:g}, dmax (X,u) L={LY.DMAX['L']} V={LY.DMAX['V']} "
            f"R={LY.DMAX['R']}, P10.3 gate theta >= {LY.THETA_GATE:g} (du halved until it holds), R3L T "
            f"{LY.T3_LO:g}-{LY.T3_HI:g} K, R3V T {LY.T3_LO:g}-{LY.T3V_HI:g} K, g-row origin dT_sat "
            f"{V.DT_SAT_TARGET * 1e3:g} mK (T3 section 7); realised theta = w_gate/w(-1) / w_gate/w(+1): "
            + "; ".join(th))


def build_candidate(kind: str, degrees: dict, n_verify: int, log) -> tuple:
    phases, diag = LY.build(kind, degrees, log=log)
    errs, sweeps, blends, edges, stab, ok = {}, {}, {}, {}, {}, True
    for ph in phases:
        for P in ph.patches:
            ref = V.sample_claimed(P.name, n_verify, np.random.default_rng(20261216))
            pr = V.evaluate(ph, ref)
            e = V.errors(pr, ref, kind)
            tx, tu = V.tails(P)
            e.update(tail_X=tx, tail_u=tu, w_min=V.w_min(P), N=degrees[P.name], meets=int(V.meets(e)))
            errs[(ph.name, P.name)] = e
            sweeps[P.name] = V.extension_sweep(P, kind)
            sweeps[P.name]["join"] = V.join_check(P)
            # the join is reported; the identity itself is certified by the C++ reader (format section 8)
            ok &= sweeps[P.name]["bounded"] and e["not_in_table"] == 0
        blends[ph.name] = V.blend_report(ph, 500, np.random.default_rng(7))
        for row in blends[ph.name]:
            ok &= row["stable"] == row["npts"] and row["invalid"] == 0
        edges[ph.name] = V.band_edge_report(ph)
        for row in edges[ph.name]:
            ok &= row["good"] == row["npts"]
        stab[ph.name] = V.extension_stability(ph)
    return phases, diag, errs, sweeps, blends, edges, stab, ok


def fmt_err(e: dict) -> str:
    keys = ("N", "npts", "psi", "T", "p_rel", "c2_rel", "cv_rel", "g", "g_tol", "d3", "tail_X", "tail_u", "meets")
    return " ".join(f"{k}={e[k]:.3g}" if isinstance(e[k], float) else f"{k}={e[k]}" for k in keys)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "data" / "eos"))
    ap.add_argument("--n-verify", type=int, default=3000)
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    report = []
    log = lambda s: (print(s), report.append(s))  # noqa: E731
    wrep = cheb.verify_weights()
    log(f"blend weights (exact arithmetic, Chebyshev series = classical smoothstep, end values, flatness): {wrep}")
    all_ok = all(wrep.values())
    meta = provenance()
    for kind in ("A", "B"):
        deg = LY.DEGREES[kind]
        meta["degrees"] = " ".join(f"{k}={v}" for k, v in deg.items())
        log(f"== candidate {kind} ({'s(rho,e)' if kind == 'A' else 'f(rho,T)'}) ==")
        phases, diag, errs, sweeps, blends, edges, stab, ok = build_candidate(kind, deg, args.n_verify, log)
        all_ok &= ok
        meta["geometry"] = geometry_text(phases)
        for (phn, pn), e in errs.items():
            log(f"  {phn:7s} {pn}: {fmt_err(e)} w_min={e['w_min']:.3g}")
        for pn, s in sweeps.items():
            log(f"  extension {pn}: C3 join of stored pieces (reference coords) {s['join']:.1e}; relative jump "
                f"of the physical 3-jet over a 2e-7 step across edges/corners {s['rel_jump']:.2e}, "
                f"{s['n_extended']} extended states finite, {s['n_invalid_beyond']} beyond d_max invalid, "
                f"bounded by l1 of pieces: {s['bounded']}")
        for phn, rows in blends.items():
            for r in rows:
                log(f"  blend {phn} band {r['band']} [{r['lo']:.6g}, {r['hi']:.6g}]: " +
                    " ".join(f"{k}={v:.3g}" if isinstance(v, float) else f"{k}={v}"
                             for k, v in r.items() if k not in ("band", "lo", "hi")))
        for phn, rows in edges.items():
            for r in rows:
                log(f"  band edge {phn} band {r['band']} {r['edge']} +-1 ulp, full claimed transverse range: "
                    f"{r['good']}/{r['npts']} in_table and stable (not in_table: {r['not_in_table']})")
        for phn, rows in stab.items():
            for r in rows:
                log(f"  D19 stability indicator {phn} {r['patch']} extension grid: {r['extended']} extended states, "
                    f"c_v <= 0: {r['cv_nonpos']}, (dp/drho)_T <= 0: {r['dpdrho_T_nonpos']} (reported, status stays "
                    f"extended)")
        log(f"  geometry: {meta['geometry']}")
        checks = {ph.name: V.check_vectors(ph, np.random.default_rng(99)) for ph in phases}
        path = out / f"if97_surrogate_{kind}.txt"
        errs_w = {k: {kk: vv for kk, vv in v.items()} for k, v in errs.items()}
        if args.check:
            fresh = TF.comparable_lines(TF.render(kind, phases, meta, errs_w, checks))
            disk = TF.comparable_lines(path.read_bytes())
            diff = [i for i, (x, y) in enumerate(zip(fresh, disk)) if x != y]
            same = not diff and len(fresh) == len(disk)
            log(f"  --check {path.name}: byte-for-byte {'identical' if same else 'DIFFERENT'} "
                f"(except checksum and meta generator/created/command)"
                + ("" if same else f"; first differing line {diff[0] + 1 if diff else min(len(fresh), len(disk))}"))
            all_ok &= same
            continue
        digest = TF.write(str(path), kind, phases, meta, errs_w, checks)
        # round trip: the file read back reproduces the check vectors
        _, rphases, rmeta, _, rchecks = TF.read(str(path))
        worst = 0.0
        for ph in rphases:
            vec = rchecks[ph.name]
            rho = np.array([v[0] for v in vec])
            z = np.array([v[1] for v in vec])
            J, st = ph.jet(rho, z)
            for k, (r_, z_, s_, jet) in enumerate(vec):
                if s_ != int(st[k]):
                    raise AssertionError("round trip: status mismatch")
                if s_ == INVALID:
                    continue
                got = np.array([J.d(i, j)[k] for i, j in ((0, 0), (1, 0), (0, 1), (2, 0), (1, 1), (0, 2), (3, 0),
                                                          (2, 1), (1, 2), (0, 3))])
                worst = max(worst, float(np.max(np.abs(got - jet) / (np.abs(jet) + 1e-300))))
        log(f"  wrote {path.name}: sha256 {digest}, {os.path.getsize(path)} bytes, "
            f"{sum(len(c) for c in checks.values())} check vectors, round-trip max relative deviation {worst:.1e}")
        all_ok &= worst == 0.0
    log("ALL STRUCTURAL CHECKS PASSED" if all_ok else "STRUCTURAL CHECK FAILED")
    if not args.check:
        (out / "build_report.txt").write_text(
            "# tools/eos_fit/build_tables.py report (generated; MIT)\n" + "\n".join(report) + "\n")
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())

"""Generate the public decay-heat data set (T4 format, docs/theory/T4-point-kinetics.md section 3.2).

    python -I fetch.py /tmp/dhdata/endfb80
    python -I generate.py /tmp/dhdata/endfb80 ../../data/decay_heat

For each fissioning case (U-235 thermal, U-238 fast, Pu-239 thermal, Pu-241 thermal):

1. fission-pulse decay power f(t) of the fission products by summation over ENDF/B-VIII.0 (summation.py),
   components: beta = light + heavy particles (everything but electromagnetic radiation), gamma = electromagnetic,
   total = beta + gamma;
2. non-negative exponential fits (fit.py) of each component on t in [0.1, 1e9] s;
3. one data file with the total (data/decay_heat/endfb80_<case>.txt) and one per component
   (data/decay_heat/components/...), a fit/consistency report, and a table of the summation values.
"""

from __future__ import annotations

import argparse
import hashlib
import math
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from endf import library_id, read_decay, read_fission_energy, read_yields  # noqa: E402
from fetch import INPUTS, MIRROR, NFY_CROSSCHECK, OFFICIAL, verify  # noqa: E402
from fit import error_by_decade, evaluate, fit_nnls, lambda_grid  # noqa: E402
from summation import EV, build_chain, initial_vector, load_library, pulse_inventory  # noqa: E402

CASES = [  # name, spectrum, yield file, incident energy [eV], neutron file (MF1/MT458)
    ("U235", "thermal", "nfy-092_U_235.endf", 0.0253, "n-092_U_235.endf"),
    ("U238", "fast", "nfy-092_U_238.endf", 5.0e5, "n-092_U_238.endf"),
    ("PU239", "thermal", "nfy-094_Pu_239.endf", 0.0253, "n-094_Pu_239.endf"),
    ("PU241", "thermal", "nfy-094_Pu_241.endf", 0.0253, "n-094_Pu_241.endf"),
]
T_MIN, T_MAX = 0.1, 1.0e9
GRID_M = 16  # time points per doubling (about 53 per decade)
LAM_MIN, LAM_MAX, LAM_PER_DECADE = 1e-10, 30.0, 5
NUCLIDE_SHARE = 1e-4  # add lambda_i of nuclides contributing more than this fraction of f(t) somewhere ...
NUCLIDE_LAM_MAX = 1e-3  # ... and with lambda_i below this (half-life above ~12 min)
PRUNE_SHARE = 1e-6  # drop groups contributing less than this fraction of f(t) everywhere, then refit
T_SHORT = 1e-5

TERMS = ("ENDF/B-VIII.0 is public evaluated nuclear data produced by CSEWG and distributed free of charge by "
         "NNDC/BNL; neither the library files nor the NNDC download pages (checked 2026-12-16) state a licence "
         "restriction; NNDC asks users to cite D.A. Brown et al., Nucl. Data Sheets 148 (2018) 1. This file contains "
         "only numbers derived by the processing below (fitted coefficients) and public decay constants and "
         "energies; it reproduces no ENDF file and no ANSI/ANS-5.1 data.")


def git_state() -> tuple[str, bool]:
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=HERE, capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(["git", "status", "--porcelain", "--", "."], cwd=HERE, capture_output=True,
                           text=True).stdout.strip()
    return head or "unknown", bool(dirty)


def fit_component(t, f, contrib, lam_nuc):
    """NNLS fit with the lambda set = log grid + decay constants of the dominant long-lived nuclides."""
    share = (contrib / f[:, None]).max(axis=0)
    extra = lam_nuc[(share > NUCLIDE_SHARE) & (lam_nuc < NUCLIDE_LAM_MAX) & (lam_nuc > 0.1 * LAM_MIN)]
    lam = np.unique(np.concatenate([lambda_grid(LAM_MIN, LAM_MAX, LAM_PER_DECADE), extra]))
    keep = np.concatenate([[True], np.diff(lam) / lam[1:] > 1e-6])  # distinct within 1 ppm
    lam = lam[keep]
    alpha = fit_nnls(t, f, lam)
    terms = alpha[None, :] * np.exp(-np.outer(t, lam))
    active = (terms / f[:, None]).max(axis=0) > PRUNE_SHARE
    lam = lam[active]
    alpha = fit_nnls(t, f, lam)
    nz = alpha > 0
    return alpha[nz], lam[nz]


def fmt(x: float) -> str:
    return f"{x:.9e}"


def write_set(path: Path, *, title, source_lines, e_rec_j, nuclide, alpha_w, lam, actinide, comments):
    lines = [
        "# decay-heat data set; '#' starts a comment; keys are case-sensitive; one record per line",
        "# format: docs/theory/T4-point-kinetics.md section 3.2 (format_version 1, per-nuclide energy_rec_J)",
    ]
    lines += [f"# {c}" if c else "#" for c in comments]
    lines += [
        "format_version   1",
        f"title            {title}",
        f"source           {source_lines}",
        "placeholder      no",
        "energy_convention total",
        f"nuclide          {nuclide} energy_rec_J {fmt(e_rec_j)}",
    ]
    order = np.argsort(-lam)
    for j in order:
        lines.append(f"group            {nuclide} {fmt(alpha_w[j])} {fmt(lam[j])}")
    if actinide is not None:
        lines.append(actinide)
    lines.append("capture_correction  none")
    # T4 3.2: SHA-256 over the canonical text of the preceding non-comment records
    canon = "".join(" ".join(ln.split("#", 1)[0].split()) + "\n" for ln in lines if ln.split("#", 1)[0].strip())
    lines.append(f"checksum         sha256 {hashlib.sha256(canon.encode('utf-8')).hexdigest()}")
    path.write_text("\n".join(lines) + "\n")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("inputs", type=Path, help="directory from fetch.py")
    ap.add_argument("out", type=Path, help="output directory (data/decay_heat)")
    ap.add_argument("--capture-per-fission", type=float, default=0.0,
                    help="r_c (U-238 captures per fission) written to the actinide record; reactor-specific")
    ap.add_argument("--allow-dirty", action="store_true", help="allow uncommitted changes in tools/decay_heat")
    ap.add_argument("--cache", type=Path, default=None, help="npz cache for the summation results")
    args = ap.parse_args()

    problems = verify(args.inputs)
    if problems:
        print("input verification failed:\n  " + "\n  ".join(problems))
        return 1
    head, dirty = git_state()
    if dirty and not args.allow_dirty:
        print("tools/decay_heat has uncommitted changes; commit first (or --allow-dirty for a trial run)")
        return 1
    tool_id = head + ("+dirty" if dirty else "")

    dec_dir = args.inputs / "ENDF-B-VIII.0_decay"
    lib = load_library(dec_dir)
    lib_line = library_id(dec_dir / "dec-055_Cs_137.endf")
    ys = {}
    for name, _spec, yfile, energy, _nfile in CASES:
        sets = read_yields(args.inputs / "ENDF-B-VIII.0_nfy" / yfile)
        match = [s for s in sets if abs(s.energy - energy) <= 1e-6 * energy]
        if not match:
            raise SystemExit(f"{yfile}: no yields at {energy} eV")
        ys[name] = match[0].values
    chain = build_chain(lib, set().union(*[set(v) for v in ys.values()]), t_short=T_SHORT)
    Y, lost = [], {}
    for name, *_ in CASES:
        y0, lost[name] = initial_vector(chain, lib, ys[name])
        Y.append(y0)
    Y = np.array(Y).T

    if args.cache and args.cache.exists():
        z = np.load(args.cache)
        t, N = z["t"], z["N"]
    else:
        t, N, clipped = pulse_inventory(chain, Y, t0=T_MIN, t1=T_MAX, m=GRID_M)
        if args.cache:
            np.savez(args.cache, t=t, N=N)
    sel = t <= T_MAX * (1 + 1e-9)
    t, N = t[sel], N[sel]

    from scipy.linalg import solve_triangular
    e_beta = chain.e_beta + chain.e_heavy
    e_gamma = chain.e_gamma
    decays_inf = chain.lam[:, None] * solve_triangular(-chain.A, Y, lower=True)

    u239, np239 = read_decay(dec_dir / "dec-092_U_239.endf"), read_decay(dec_dir / "dec-093_Np_239.endf")
    e_u = (u239.e_lp + u239.e_em + u239.e_hp) * EV
    e_np = (np239.e_lp + np239.e_em + np239.e_hp) * EV
    actinide = (f"actinide         capture_per_fission {args.capture_per_fission:g}  U239 {fmt(e_u)} {fmt(u239.lam)}  "
                f"NP239 {fmt(e_np)} {fmt(np239.lam)}")

    out = args.out
    (out / "components").mkdir(parents=True, exist_ok=True)
    report = [
        "Decay-heat data set from ENDF/B-VIII.0 by summation: fit and consistency report",
        f"generated by tools/decay_heat/generate.py at tool commit {tool_id}",
        f"chain: {'; '.join(chain.notes)}",
        f"time grid: t = {T_MIN:g} s * 2^(k/{GRID_M}), {len(t)} points up to {T_MAX:g} s",
        f"lambda set: log grid {LAM_MIN:g}..{LAM_MAX:g} /s, {LAM_PER_DECADE} per decade, plus lambda_i of nuclides "
        f"with share > {NUCLIDE_SHARE:g} and lambda_i < {NUCLIDE_LAM_MAX:g} /s; groups below {PRUNE_SHARE:g} share "
        f"pruned",
        "",
    ]
    table_cols = ["t_s"]
    table = [t[::GRID_M]]

    for c, (name, spec, yfile, energy, nfile) in enumerate(CASES):
        comp_e = {"total": e_beta + e_gamma, "beta": e_beta, "gamma": e_gamma}
        q = read_fission_energy(args.inputs / "ENDF-B-VIII.0_neutrons" / nfile, energy)
        e_rec_j = q["ER"] * EV
        yid = library_id(args.inputs / "ENDF-B-VIII.0_nfy" / yfile)
        report.append(f"== {name} {spec} (yields at {energy:g} eV, {yfile}: {yid})")
        report.append(f"   independent yields not used: {', '.join(f'{k} {v:.2e}' for k, v in lost[name].items())}"
                      f" (sum of used yields {Y[:, c].sum():.6f})")
        report.append(f"   MF1/MT458 at {energy:g} eV: ER = {q['ER'] / 1e6:.3f} MeV, EB = {q['EB'] / 1e6:.3f} MeV, "
                      f"EGD = {q['EGD'] / 1e6:.3f} MeV")
        for comp, e in comp_e.items():
            contrib = e[None, :] * chain.lam[None, :] * N[:, :, c]
            f = contrib.sum(axis=1)
            alpha, lam = fit_component(t, f, contrib, chain.lam)
            g = evaluate(t, alpha, lam)
            errs = error_by_decade(t, f, g)
            e_inf = float(e @ decays_inf[:, c])
            e_win = float(e @ (chain.lam * solve_triangular(-chain.A, N[0, :, c] - N[-1, :, c], lower=True)))
            fit_inf = float(np.sum(alpha / lam))
            fit_win = float(np.sum(alpha / lam * (np.exp(-lam * T_MIN) - np.exp(-lam * T_MAX))))
            report.append(f"   {comp:5s}: {len(lam)} groups; max |rel err| {np.abs(g / f - 1).max():.2e}; by decade "
                          + " ".join(f"[{a:.0e},{b:.0e}] {mx:.1e}" for a, b, mx, _ in errs))
            report.append(f"          energy (MeV/fission): summation 0..inf {e_inf / 1e6:.4f}, "
                          f"{T_MIN:g}..{T_MAX:g} s {e_win / 1e6:.4f}; fit sum(alpha/lambda) {fit_inf / 1e6:.4f}, "
                          f"fit {T_MIN:g}..{T_MAX:g} s {fit_win / 1e6:.4f}")
            table_cols.append(f"{name}_{comp}_MeV_per_s")
            table.append(f[::GRID_M] / 1e6)

            comments = [
                f"Fission-product decay heat after a fission pulse, {name} {spec} fission "
                f"(ENDF/B-VIII.0 yields at {energy:g} eV), component: {comp}"
                + ("" if comp == "total" else " ONLY (not a total decay-heat set; total = beta + gamma)"),
                "",
                "SOURCE",
                f"  decay data : ENDF/B-VIII.0 radioactive decay sublibrary ({lib_line.split('MATERIAL')[0].strip()}, "
                "DIST-FEB18), MF8/MT457: half-lives, mean decay energies, branching ratios",
                f"  yields     : ENDF/B-VIII.0 neutron-induced fission product yields, {yfile} (England-Rider, "
                "ENDF-349), MF8/MT454 independent yields",
                f"  E_rec      : ENDF/B-VIII.0 neutron sublibrary {nfile}, MF1/MT458 at {energy:g} eV: "
                "ER = EFR+ENP+END+EGP+EGD+EB (total less neutrinos; capture gammas not included)",
                f"  obtained   : {OFFICIAL['base']}ENDF-B-VIII.0_{{decay,nfy,neutrons}}.zip (NNDC, official), "
                f"retrieved {OFFICIAL['retrieved']};",
                "               zip SHA-256: " + ", ".join(f"{k} {v}" for k, v in OFFICIAL["zips"].items()) + ";",
                "               extracted files verified by SHA-256:",
                f"               decay sublibrary digest {INPUTS['ENDF-B-VIII.0_decay']['digest']}",
                f"               {yfile} {INPUTS['ENDF-B-VIII.0_nfy/' + yfile]}",
                f"               {nfile} {INPUTS['ENDF-B-VIII.0_neutrons/' + nfile]}",
                f"  mirrors    : identical files in {MIRROR['url']}@{MIRROR['commit']} (fetch.py --mirror); "
                f"{INPUTS['ENDF-B-VIII.0_decay']['crosscheck']}; {NFY_CROSSCHECK}",
                f"  terms      : {TERMS}",
                "",
                "PROCESSING (tools/decay_heat, MIT)",
                f"  tool commit: {tool_id}",
                "  summation  : Bateman equations dN/dt = A N, N(0) = independent yields, for all radioactive fission",
                f"               products ({len(chain.keys)} nuclides; half-lives < {T_SHORT:g} s collapsed into their "
                "daughters);",
                "               N(t) = exp(A t) N(0) by matrix exponentials and repeated squaring on the grid",
                f"               t = {T_MIN:g} s * 2^(k/{GRID_M}) up to {T_MAX:g} s (see summation.py, selftest.py)",
                "  components : beta = mean light-particle + heavy-particle energy (E_LP + E_HP),",
                "               gamma = mean electromagnetic energy (E_EM)",
                f"  fit        : f(t) = sum_j alpha_j exp(-lambda_j t), alpha_j >= 0 by NNLS in relative norm on "
                f"[{T_MIN:g}, {T_MAX:g}] s;",
                f"               lambda_j from a log grid ({LAM_PER_DECADE}/decade, {LAM_MIN:g}..{LAM_MAX:g} /s) "
                "plus decay constants of dominant long-lived nuclides",
                f"  fit error  : max |rel err| {np.abs(g / f - 1).max():.2e}; per decade: "
                + " ".join(f"{a:.0e}:{mx:.1e}" for a, _b, mx, _ in errs),
                f"  energy     : sum(alpha/lambda) = {fit_inf / 1e6:.4f} MeV; summation {T_MIN:g}..{T_MAX:g} s "
                f"{e_win / 1e6:.4f} MeV, 0..inf {e_inf / 1e6:.4f} MeV;",
                f"               MT458 EB+EGD = {(q['EB'] + q['EGD']) / 1e6:.3f} MeV, EB = {q['EB'] / 1e6:.3f}, "
                f"EGD = {q['EGD'] / 1e6:.3f}",
                "  validity   : fit range 0.1 s .. 1e9 s; NOT valid for t < 0.1 s (no data constrain the fit there);",
                "               fission pulse, no neutron capture in fission products (capture_correction none);",
                "               no uncertainty curve (alpha_sigma absent)",
                "  actinide   : U-239 and Np-239 half-lives and mean decay energies (E_LP+E_EM+E_HP) from the same",
                "               decay sublibrary; capture_per_fission r_c is reactor-specific and is NOT supplied here "
                f"(written as {args.capture_per_fission:g})",
                "",
            ]
            path = (out / f"endfb80_{name}_{spec}.txt") if comp == "total" else \
                (out / "components" / f"endfb80_{name}_{spec}_{comp}.txt")
            title = f"ENDF/B-VIII.0 summation, {name} {spec} fission pulse, {comp} decay heat (exponential fit)"
            write_set(path, title=title,
                      source_lines=f"summation calculation from ENDF/B-VIII.0 decay + fission yield sublibraries "
                                   f"(tools/decay_heat @ {tool_id[:12]})",
                      e_rec_j=e_rec_j, nuclide=name, alpha_w=alpha * EV, lam=lam,
                      actinide=actinide if comp == "total" else None, comments=comments)
            assert np.all(alpha >= 0) and np.all(lam > 0) and len(np.unique(lam)) == len(lam)
            assert fit_inf < q["ER"], "energy partition violated"
        report.append("")

    (out / "fit_report.txt").write_text("\n".join(report) + "\n")
    hdr = ("# Fission-pulse decay power f(t) [MeV/s per fission] of the fission products, ENDF/B-VIII.0 summation\n"
           f"# (tools/decay_heat/generate.py @ {tool_id}); exact summation values (not the fit) at t = 0.1 s * 2^k.\n"
           "# beta = E_LP + E_HP, gamma = E_EM, total = beta + gamma. Cases: U235 thermal, U238 fast (0.5 MeV),\n"
           "# PU239 thermal, PU241 thermal.\n")
    np.savetxt(out / "endfb80_pulse_summation.csv", np.array(table).T, delimiter=",", fmt="%.6e",
               header=",".join(table_cols), comments="")
    txt = (out / "endfb80_pulse_summation.csv").read_text()
    (out / "endfb80_pulse_summation.csv").write_text(hdr + txt)
    print("\n".join(report))
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Validation of the fitted decay-heat data set against fission decay-heat measurements.

    python -I validate.py ../../data/decay_heat /tmp/dhdata/conderc      (downloads the files if absent)

Measurements: IAEA Nuclear Data Section, CoNDERC (Compilation of Nuclear Data Experiments for Radiation
Characterisation), fission decay heat, https://www-nds.iaea.org/conderc/fission; files
https://www-nds.iaea.org/data/fission/expDataSystem/<case>/<Author>_<irradiation>.csv, downloaded one by one with plain
curl (the site refuses the combined fission.zip to automated clients, HTTP 403; it was not used) and verified against
the SHA-256 digests in FILES (retrieved RETRIEVED). The measured values are NOT copied into this repository; only C/E
statistics are written.

IAEA terms of use (https://www.iaea.org/about/terms-of-use), quoted: "IAEA content ... may be adapted, translated,
copied, printed and downloaded for private study, research and teaching purposes, and for use in commercial and
non-commercial products or services, provided that appropriate acknowledgement of the IAEA as the source is given";
"The data in the IAEA digital repositories and databases is provided free of charge for educational and informational
use. The repositories and databases may contain data submitted by third parties, in which case the IAEA shall not be
held responsible for copyright infringements related to the use of such data"; and "This Site may include third party
copyright material for which rights and permissions must be obtained from the copyright holder(s) indicated."
The measurements are those of the original authors (REFERENCES); only derived C/E statistics are published here.

Reading the files (my interpretation, stated so that it can be checked): columns T, beta, dbeta, gamma, dgamma, total,
dtotal; '-', empty and 0 are 'no value'. Despite the 'MeV/f/s' header, values of pulse files are t*f(t) [MeV/fission]
(they are nearly constant over decades, as t*f is for f ~ t^-1.2); values of irradiation files are P(t)/F [MeV per
fission/s] after T s at a constant fission rate F, with T(s) the cooling time. File-specific handling:
  * Jurney (gamma measurement, LA-7620-MS): the gamma value is the first numeric field after T (columns are shifted
    in the U-235 file);
  * a file whose times decrease contains several series (Dickens Pu-239); each series is a case;
  * Yarnell_20000: the header says 'Akiyama, Pulse'; the file name (20000 s irradiation) is used;
  * Baumung_200 (rising values, quantity unclear) and Fisher_pulse (eight columns, quantity unclear) are skipped.
The fit is evaluated as t*f(t) = t*sum_j alpha_j exp(-lambda_j t) for pulses, and as
sum_j alpha_j/lambda_j exp(-lambda_j t) (1 - exp(-lambda_j T)) for irradiations (T4 Proposition 3.1).

Sanity check: a Way-Wigner-type power law for U-235 (see WAY_WIGNER), factor-of-two agreement expected.
"""

from __future__ import annotations

import hashlib
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from t4format import load  # noqa: E402

BASE = "https://www-nds.iaea.org/data/fission/expDataSystem/"
CONDERC_URL = "https://www-nds.iaea.org/conderc/fission"
RETRIEVED = "2026-12-16"
MEV = 1.602176634e-13  # J per MeV
SKIP = {"Baumung", "Fisher"}

FILES = {  # <case>/<Author>_<irradiation> -> SHA-256 of the file as served
    "Pu239_thermal/Dickens_pulse": "6bc5b5fc30a23fb8a67889c7c35cf0604ed454645a7ef58a7ebedf104f224eb7",
    "Pu239_thermal/Jurney_20000": "05738fc51744fb6d1a86ab2c1779c7885d7b48cf7d17ff6e1e0979aeb3f20d8b",
    "Pu239_thermal/Lowell_pulse": "f32a2aee8f40116690fc3435b5fd920ed464714d67802d33001683a84388e7a3",
    "Pu239_thermal/McNair_10": "8376783183a1fe8f21503dde0378716e5ec2783c7f8c7c7a7ef7917e6db08595",
    "Pu239_thermal/McNair_100": "1f20521576258778d94210f69daee4c5d83935e5e11e60c49b5ff886f9da02d6",
    "Pu239_thermal/McNair_1000": "ce6daa17991f0a61291588508fa8f231f30a2be29641d57845d8a82335c1d67c",
    "Pu239_thermal/McNair_10000": "1d9e6e43b027b28263119e253e2b718a1aca51149b073cec8ef2e6dc5476a388",
    "Pu239_thermal/McNair_100000": "e3e8b8384bd2186dd4c7ef1572cb2b0e30be09fe43257057a56e09e43da09a0f",
    "Pu239_thermal/Tobias_pulse": "c66136d9b6db0a1336eb58faafd218bb2c01b78e27db28c518de5a9540c1d05f",
    "Pu239_thermal/Yarnell_20000": "51841a47a23d38a1f0459ccf542148e98cb8f23e5be152c499c8eb7468dcedec",
    "Pu241_thermal/Dickens_pulse": "db7d2c2c9092e766dc17b0b21fa25b992fc3e0752ccae66ecb658b7db032b72b",
    "U235_thermal/Baumung_200": "fc0fe28590dbb65b452f7e3b388c04f1391bb869876e2eeb20b6681e3bf5cbfc",
    "U235_thermal/Dickens_pulse": "2a0442af2c232a86b07c198680461f5acfd3530bcf78bb3d23967f34a018f47b",
    "U235_thermal/Jurney_20000": "73c8374feeff373e5cde9a3e108f01b6635d4dba6c9a4355dea2f8103002e6aa",
    "U235_thermal/Lott_100": "07aa1a17156abbf8a50f642ca1b6136f02997dd1872cdc5bc564aa324ac8301e",
    "U235_thermal/Lott_1000": "5869e8ec356faa80a11280b5dd1cf9d79a29047d4642ee2a2adad520305512ef",
    "U235_thermal/Lott_5000": "d1e5fba8819f1515290d077a251aa8ccacc53902800aa8064b4d287ff6471b5e",
    "U235_thermal/Lowell_pulse": "e3e2472dd019c65d131d3b60384172c5ab13206fdb729356373d307705f7c729",
    "U235_thermal/MacMahon_10": "2791f24d111e0be55529ca82bf4735566568193baf8338c762cbe3a1114bf03e",
    "U235_thermal/MacMahon_100": "2d101d8a5fa17c54f9df659f7d6ae5844524adcba51d58aa46b4f1385a3e7cbb",
    "U235_thermal/MacMahon_1000": "bf0417e78ac6733bfdde58e1a278e96024e08cea85fed4bad60819246402cdfc",
    "U235_thermal/MacMahon_10000": "3dbbdf3edf60cacb7ec748830255cdfa5670db06040fac1c1108ced0f618cc6d",
    "U235_thermal/MacMahon_100000": "74f72477aef41034369b46466dd426b0da7c2482f62b3ba1b0ac3e2d2410fa52",
    "U235_thermal/McNair_10": "4ae7e4b06fe476af10605e09aadf4031102211fd8021a0c08f40585c43736211",
    "U235_thermal/McNair_100": "ded4fe3251b9146819965de1cbdb14aea7847cba1ee705cf025f53d73149c5e5",
    "U235_thermal/McNair_1000": "4e567ff04dccd2d0f96b405da8887625bd70b60b06e9e12886cbd0ecabd544c3",
    "U235_thermal/McNair_10000": "8f775873fdaf9c965d27d340973c7568e7f97f747836e14348cb7f8fbc71a1c4",
    "U235_thermal/McNair_100000": "368477427ee936b947a59e089d74932c6f5ecc133083abf04a18c3fe74cbf729",
    "U235_thermal/Scobie_10000": "222d900375e95010c1bfca73ec8c2086d4db0300a760ce1bdc03b38c7a3ae8de",
    "U235_thermal/Scobie_100000": "d5903d0593e5ba14995a187a7d63b10217df43daf1d427424883a1c377a8540d",
    "U235_thermal/Tobias_pulse": "f83e6d5ca6e5c5b34a8cda217dd1cacf9ac25e9d0bfd37c2e22478d14dfec39d",
    "U235_thermal/Yarnell_20000": "3d35f4bb7bcf167a5ec2dae8371093b65bea9d6a687156a0be552be23a3aad0c",
    "U238_fast/Akiyama_pulse": "d4f7e40441061cae032bd6747cb9b011f656b625cd09c0c092561fc9899369b8",
    "U238_fast/Fisher_pulse": "9ec2471a8e44edad047f0ef9b7acf3d50f4bf0cf594e5374cd762008950aa666",
    "U238_fast/Lowell_pulse": "988b09fa4c2b7ec91ceb4b68ca25596c1dd6aa9b08a591e483dd11d9f153f455",
}

# Primary references of the data sets (as listed on the CoNDERC fission page and its documentation).
REFERENCES = {
    "Dickens": "J.K. Dickens et al., ORNL/NUREG-14 (1979) (U-235); J.K. Dickens, ORNL/TM-10094 (1986)",
    "Akiyama": "M. Akiyama et al., J. At. Energy Soc. Japan 24 (1982) 709 (gamma) and 803 (beta) "
               "(files akiyama_nst_24_8_709_1982.pdf, akiyama_nst_24_10_803_1982.pdf on the CoNDERC page)",
    "Tobias": "A. Tobias, Derivation of decay heat benchmarks for U235 and Pu239 by a least squares fit to measured "
              "data, CEGB (1989)",
    "Lowell": "W.A. Schier, G.P. Couchell, University of Massachusetts Lowell, DOE/ER/40723-4 (1997)",
    "Yarnell": "J.L. Yarnell, P.J. Bendt, LA-NUREG-6713 (1977), LA-7452-MS (1978)",
    "Lott": "M. Lott, G. Lhiaubet, F. Defreche, J. Nucl. Energy 27 (1973) 597",
    "Jurney": "E.T. Jurney, P.J. Bendt, T.R. England, LA-7620-MS (1979)",
    "MacMahon": "T.D. MacMahon, R. Wellum, H.W. Wilson, J. Nucl. Energy 24 (1970) 493",
    "Scobie": "J. Scobie, R.D. Scott, H.W. Wilson, J. Nucl. Energy 25 (1971) 1",
    "McNair": "A. McNair et al., J. Nucl. Energy 23 (1969) 73 and 697",
}

# Way-Wigner-type power law as commonly quoted in textbooks (K. Way, E.P. Wigner, Phys. Rev. 73 (1948) 1318):
# beta 1.26 t^-1.2 and gamma 1.40 t^-1.2 MeV/s per fission, t in s. Order-of-magnitude sanity check only.
WAY_WIGNER = {"beta": 1.26, "gamma": 1.40, "total": 2.66, "exponent": -1.2, "t_range": (10.0, 8.64e6)}

CASES = {"U235_thermal": "U235_thermal", "U238_fast": "U238_fast", "PU239_thermal": "Pu239_thermal",
         "PU241_thermal": "Pu241_thermal"}
COLUMNS = {"beta": 1, "gamma": 3, "total": 5}


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def fetch(dest: Path) -> None:
    for rel, digest in FILES.items():
        p = dest / f"{rel}.csv"
        if p.exists() and sha256(p) == digest:
            continue
        p.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["curl", "-sSf", "--retry", "3", "-o", str(p), f"{BASE}{rel}.csv"], check=True)
        time.sleep(0.5)
    bad = [rel for rel, d in FILES.items() if sha256(dest / f"{rel}.csv") != d]
    if bad:
        raise SystemExit(f"SHA-256 mismatch: {bad}")


def _value(s: str):
    s = s.strip()
    if s in ("", "-"):
        return None
    v = float(s)
    return v if v != 0.0 else None


def read_case(path: Path) -> list[dict]:
    """Series of {'t': [...], comp: [(i, value, sigma)]} from one CoNDERC CSV file."""
    author = path.stem.split("_")[0]
    rows = [ln.split(",") for ln in path.read_text().splitlines() if ln.strip() and not ln.startswith("#")]
    series, cur, last = [], None, None
    for r in rows:
        t = float(r[0])
        if cur is None or t <= last:
            cur = {"t": [], "beta": [], "gamma": [], "total": []}
            series.append(cur)
        last = t
        i = len(cur["t"])
        cur["t"].append(t)
        if author == "Jurney":
            vals = [(k, _value(x)) for k, x in enumerate(r[1:], 1) if _value(x) is not None]
            if len(vals) >= 2:
                cur["gamma"].append((i, vals[0][1], vals[1][1]))
            continue
        for comp, c in COLUMNS.items():
            if len(r) > c + 1:
                v, s = _value(r[c]), _value(r[c + 1])
                if v is not None:
                    cur[comp].append((i, v, s or 0.0))
    return series


def comp_set(data: Path, setname: str, comp: str) -> dict:
    f = data / f"endfb80_{setname}.txt" if comp == "total" else data / "components" / f"endfb80_{setname}_{comp}.txt"
    nd = next(iter(load(f)["nuclides"].values()))
    g = np.array(nd["groups"])
    return {"alpha_MeV": g[:, 0] / MEV, "lam": g[:, 1]}


def pulse(rec, t):
    return np.exp(-np.outer(t, rec["lam"])) @ rec["alpha_MeV"]


def irradiation(rec, t, T):
    a, lam = rec["alpha_MeV"], rec["lam"]
    return np.exp(-np.outer(t, lam)) @ (a / lam * -np.expm1(-lam * T))


def main(data: Path, meas: Path) -> int:
    fetch(meas)
    out = ["Validation of the ENDF/B-VIII.0 summation data set (exponential fits) against fission decay-heat "
           "measurements",
           f"measurements: IAEA Nuclear Data Section, CoNDERC fission decay heat ({CONDERC_URL}),",
           f"files {BASE}<case>/<file>.csv retrieved {RETRIEVED}, SHA-256 verified (tools/decay_heat/validate.py);",
           "measured values are not reproduced here. C/E = calculated / measured; z = (C - E) / sigma_E.",
           "",
           f"{'case':38s} {'qty':5s} {'n':>3s} {'t range [s]':>17s} {'mean C/E':>8s} {'min':>6s} {'max':>6s} "
           f"{'rms z':>6s}"]
    used = set()
    for setname, folder in CASES.items():
        sets = {c: comp_set(data, setname, c) for c in ("total", "beta", "gamma")}
        for rel in sorted(k for k in FILES if k.startswith(folder + "/")):
            path = meas / f"{rel}.csv"
            author, irr = path.stem.split("_")
            if author in SKIP:
                continue
            T = 0.0 if irr == "pulse" else float(irr)
            for n, s in enumerate(series := read_case(path)):
                name = path.stem + (f"_series{n + 1}" if len(series) > 1 else "")
                for comp in ("beta", "gamma", "total"):
                    if not s[comp]:
                        continue
                    idx = np.array([i for i, _, _ in s[comp]])
                    t = np.array(s["t"])[idx]
                    E = np.array([v for _, v, _ in s[comp]])
                    sig = np.array([u for _, _, u in s[comp]])
                    ok = t >= 0.1  # the fit is not valid below 0.1 s
                    t, E, sig = t[ok], E[ok], sig[ok]
                    if not len(t):
                        continue
                    C = t * pulse(sets[comp], t) if T == 0.0 else irradiation(sets[comp], t, T)
                    r = C / E
                    z = (C - E) / np.where(sig > 0, sig, np.nan)
                    used.add(author)
                    out.append(f"{setname + ' / ' + name:38s} {comp:5s} {len(t):3d} {t.min():8.2g}-{t.max():8.2g} "
                               f"{r.mean():8.3f} {r.min():6.3f} {r.max():6.3f} {np.sqrt(np.nanmean(z ** 2)):6.2f}")
    out += ["", "references:"] + [f"  {a}: {REFERENCES[a]}" for a in sorted(used) if a in REFERENCES]
    out += [f"skipped: {', '.join(sorted(SKIP))} (quantity in the file could not be identified unambiguously)"]

    t = np.logspace(np.log10(WAY_WIGNER["t_range"][0]), np.log10(WAY_WIGNER["t_range"][1]), 41)
    out += ["", "sanity check (U-235 thermal): ratio fit / Way-Wigner-type power law "
                f"c t^{WAY_WIGNER['exponent']} MeV/s per fission, t = 10 s .. 100 d"]
    allok = True
    for c in ("beta", "gamma", "total"):
        r = pulse(comp_set(data, "U235_thermal", c), t) / (WAY_WIGNER[c] * t ** WAY_WIGNER["exponent"])
        ok = 0.5 <= r.min() and r.max() <= 2.0
        allok &= ok
        out.append(f"  {c:5s}: ratio {r.min():.2f} .. {r.max():.2f}  {'PASS' if ok else 'FAIL'} (factor 2)")
    text = "\n".join(out) + "\n"
    (data / "validation_report.txt").write_text(text)
    print(text)
    return 0 if allok else 1


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    sys.exit(main(Path(args[0]), Path(args[1] if len(args) > 1 else "/tmp/dhdata/conderc")))

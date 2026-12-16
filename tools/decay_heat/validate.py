"""Validation of the fitted decay-heat data set against fission decay-heat measurements.

    python -I validate.py ../../data/decay_heat /tmp/dhdata/nis

Measurements: the IAEA CoNDERC fission decay-heat archive (official source CONDERC_URL, data under
https://www-nds.iaea.org/data/fission/expDataSystem/), read here from its JSON conversion in github.com/nuclidahq/nis,
benchmarks/fission_decay_heat, at the pinned commit NIS_COMMIT (fetched with --fetch), because the IAEA file server
refuses plain automated downloads (HTTP 403). On 2026-12-16 the official CSV files U235_thermal/Dickens_pulse,
U235_thermal/Tobias_pulse, U235_thermal/MacMahon_1000, Pu241_thermal/Dickens_pulse and U238_fast/Akiyama_pulse were
read from the IAEA site and found identical (times, values, uncertainties) to the conversion. IAEA terms of use
(https://www.iaea.org/about/terms-of-use): IAEA content may be used and reproduced with acknowledgement of the IAEA as
the source; database data are provided free of charge for educational and informational use and may include third-party
data. The measured values are NOT copied into this repository; only C/E statistics are written. Original references are listed
in REFERENCES. Pulse data are t*f(t) [MeV/fission]; irradiation data are P(t)/F [MeV per fission/s] after an
irradiation of T s at a constant fission rate F, computed from the fit as sum_j alpha_j/lambda_j exp(-lambda_j t)
(1 - exp(-lambda_j T)) (the convolution of T4 Proposition 3.1).

Sanity check: a Way-Wigner-type power law for U-235 (see WAY_WIGNER), factor-of-two agreement expected.
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

CONDERC_URL = "https://www-nds.iaea.org/conderc/fission"
NIS_URL = "https://github.com/nuclidahq/nis"
NIS_COMMIT = "96f0e99cca2e74f9e9877db3d3cee3e327ae8a60"
NIS_DIR = "benchmarks/fission_decay_heat"
MEV = 1.602176634e-13  # J per MeV

# References as given in the converted archive (benchmark.json of the pinned commit), quoted verbatim.
REFERENCES = {
    "Dickens": "J.K. Dickens et al., Fission product energy release for times following thermal-neutron fission of "
               "U235 between 2 and 14000 seconds, ORNL/NUREG-14 (1979); J.K. Dickens, ORNL/TM-10094 (1986)",
    "Akiyama": "M. Akiyama et al., J. Nucl. Sci. Technol. 24 (1982) 709-722 (gamma) and 803-816 (beta)",
    "Tobias": "A. Tobias, Derivation of decay heat benchmarks for U235 and Pu239 by a least squares fit to measured "
              "data, CEGB (1989)",
    "Lowell": "W.A. Schier, G.P. Couchell, DOE/ER/40723-4, University of Massachusetts Lowell (1997)",
    "Yarnell": "J.L. Yarnell, P.J. Bendt, LA-NUREG-6713 (1977) and LA-7452-MS (1978)",
    "Lott": "M. Lott, G. Lhiaubet, F. Defreche, Journal of Nuclear Energy 27 (1973) 597-605",
    "Jurney": "E. Jurney, P. Bendt, T. England, Fission product gamma spectra, LA-7620-MS (1979)",
    "MacMahon": "T.D. MacMahon, R. Wellum, H.W. Wilson, Journal of Nuclear Energy 24 (1970) 493-501",
    "Scobie": "J. Scobie, R.D. Scott, H.W. Wilson, Journal of Nuclear Energy 25 (1971) 1-10",
    "McNair": "A. McNair et al., Journal of Nuclear Energy 23 (1969) 73-86 (U235) and 697-703 (Pu239)",
    "Murphy": "M. Murphy et al., AEEW-R 1212, UK Atomic Energy Authority (1979)",
}

# Way-Wigner-type power law as commonly quoted in textbooks (e.g. S. Glasstone, A. Sesonske, Nuclear Reactor
# Engineering): beta 1.26 t^-1.2 and gamma 1.40 t^-1.2 MeV/s per fission, t in s, roughly 10 s .. 100 d.
# Used only as an order-of-magnitude sanity check (coefficients quoted from the textbook form, not a data source).
WAY_WIGNER = {"beta": 1.26, "gamma": 1.40, "total": 2.66, "exponent": -1.2, "t_range": (10.0, 8.64e6)}

# data-set file -> CoNDERC folder
CASES = {"U235_thermal": "U235_thermal", "U238_fast": "U238_fast", "PU239_thermal": "Pu239_thermal",
         "PU241_thermal": "Pu241_thermal"}
QUANTITY = {"beta_heat": "beta", "gamma_heat": "gamma", "decay_heat": "total"}


def load_set(path: Path) -> dict:
    """Reader of the T4 decay-heat data format (section 3.2); validates the load-time rules."""
    rec = {"groups": [], "actinide": None}
    for raw in path.read_text().splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        key, *rest = line.split()
        if key == "group":
            rec["groups"].append((rest[0], float(rest[1]), float(rest[2])))
        elif key == "energy_rec_J":
            rec["energy_rec_J"] = float(rest[0])
        elif key == "actinide":
            rec["actinide"] = rest
        else:
            rec[key] = " ".join(rest)
    a = np.array([g[1] for g in rec["groups"]])
    lam = np.array([g[2] for g in rec["groups"]])
    assert rec["format_version"] == "1" and rec["placeholder"] == "no"
    assert np.all(lam > 0) and len(np.unique(lam)) == len(lam), "lambda must be positive and distinct"
    assert np.all(a >= 0), "alpha must be non-negative"
    assert np.sum(a / lam) < rec["energy_rec_J"], "energy partition: sum alpha/lambda >= E_rec"
    rec["alpha_MeV"] = a / MEV
    rec["lam"] = lam
    return rec


def pulse(rec, t):
    return np.exp(-np.outer(t, rec["lam"])) @ rec["alpha_MeV"]


def irradiation(rec, t, T):
    a, lam = rec["alpha_MeV"], rec["lam"]
    return np.exp(-np.outer(t, lam)) @ (a / lam * -np.expm1(-lam * T))


def fetch_nis(dest: Path) -> None:
    with tempfile.TemporaryDirectory(prefix="dh_nis_") as tmp:
        repo = Path(tmp) / "nis"
        repo.mkdir()
        for args in (["init", "-q"], ["remote", "add", "origin", NIS_URL], ["config", "core.sparseCheckout", "true"]):
            subprocess.run(["git", *args], cwd=repo, check=True)
        (repo / ".git/info/sparse-checkout").write_text(f"/{NIS_DIR}/*/*.json\n")
        subprocess.run(["git", "fetch", "-q", "--depth", "1", "--filter=blob:none", "origin", NIS_COMMIT], cwd=repo,
                       check=True)
        subprocess.run(["git", "checkout", "-q", "FETCH_HEAD"], cwd=repo, check=True)
        dest.mkdir(parents=True, exist_ok=True)
        for p in (repo / NIS_DIR).glob("*/*.json"):
            (dest / p.parent.name).mkdir(exist_ok=True)
            (dest / p.parent.name / p.name).write_bytes(p.read_bytes())


def main(data: Path, nis: Path) -> int:
    if "--fetch" in sys.argv or not nis.exists():
        fetch_nis(nis)
    out = ["Validation of the ENDF/B-VIII.0 summation data set (exponential fits) against fission decay-heat "
           "measurements",
           f"measurements: IAEA CoNDERC fission archive ({CONDERC_URL}; acknowledgement: IAEA Nuclear Data Section),",
           f"read from its conversion {NIS_URL} @ {NIS_COMMIT} ({NIS_DIR}); five official CSV files checked identical;",
           "measured values are not reproduced here. C/E = calculated / measured; z = (C - E) / sigma_E.",
           "",
           f"{'case':38s} {'qty':5s} {'n':>3s} {'t range [s]':>17s} {'mean C/E':>8s} {'min':>6s} {'max':>6s} "
           f"{'rms z':>6s}"]
    used = set()
    for setname, folder in CASES.items():
        sets = {"total": load_set(data / f"endfb80_{setname}.txt")}
        for comp in ("beta", "gamma"):
            sets[comp] = load_set(data / "components" / f"endfb80_{setname}_{comp}.txt")
        for case in sorted((nis / folder).glob("*.json")):
            d = json.loads(case.read_text())
            author = case.stem.split("_")[0]
            if author == "Baumung":  # t*P(t) over the fissions of a 200 s irradiation; not a pulse quantity
                continue
            dt = np.array(d["steps"]["dt_s"])
            rates = d["steps"].get("fission_rate_per_s")
            T = float(dt[0]) if rates and rates[0] > 0 else 0.0
            tend = np.cumsum(dt)
            for m in d["measurements"]:
                comp = QUANTITY.get(m["quantity"])
                if comp is None:
                    continue
                t = tend[m["steps"]] - T
                E = np.array(m["values"])
                s = np.array(m["uncertainties"])
                ok = (t >= 0.1) & (E > 0)
                if not ok.any():
                    continue
                t, E, s = t[ok], E[ok], s[ok]
                if T == 0.0:
                    C = t * pulse(sets[comp], t)
                else:
                    C = irradiation(sets[comp], t, T)
                r = C / E
                z = (C - E) / np.where(s > 0, s, np.nan)
                used.add(author)
                out.append(f"{setname + ' / ' + case.stem:38s} {comp:5s} {len(t):3d} {t.min():8.2g}-{t.max():8.2g} "
                           f"{r.mean():8.3f} {r.min():6.3f} {r.max():6.3f} {np.sqrt(np.nanmean(z ** 2)):6.2f}")
    out += ["", "references:"] + [f"  {a}: {REFERENCES[a]}" for a in sorted(used) if a in REFERENCES]

    rec = {c: (load_set(data / "endfb80_U235_thermal.txt") if c == "total" else
               load_set(data / "components" / f"endfb80_U235_thermal_{c}.txt")) for c in ("beta", "gamma", "total")}
    t = np.logspace(np.log10(WAY_WIGNER["t_range"][0]), np.log10(WAY_WIGNER["t_range"][1]), 41)
    out += ["", "sanity check (U-235 thermal): ratio fit / Way-Wigner-type power law "
                f"c t^{WAY_WIGNER['exponent']} MeV/s per fission, t = 10 s .. 100 d"]
    allok = True
    for c in ("beta", "gamma", "total"):
        r = pulse(rec[c], t) / (WAY_WIGNER[c] * t ** WAY_WIGNER["exponent"])
        ok = 0.5 <= r.min() and r.max() <= 2.0
        allok &= ok
        out.append(f"  {c:5s}: ratio {r.min():.2f} .. {r.max():.2f}  {'PASS' if ok else 'FAIL'} (factor 2)")
    text = "\n".join(out) + "\n"
    (data / "validation_report.txt").write_text(text)
    print(text)
    return 0 if allok else 1


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    sys.exit(main(Path(args[0]), Path(args[1] if len(args) > 1 else "/tmp/dhdata/nis_conderc")))

# SPDX-License-Identifier: MIT
"""Batch access to the reference IAPWS-IF97 implementation (tools/if97/if97_eval).

All fitting and verification data come from the merged C++ reference implementation
(include/stdg/eos/if97, IAPWS R7-97(2012)); nothing is re-implemented here.
"""
from __future__ import annotations

import os
import pathlib
import subprocess

import numpy as np

from jets import Jet

COLS = ("x,y,status,validity,equation,rho,T,p,u,s,h,g,f,cp,cv,w2,w,dpdrho_T,dpdT_rho,"
        "f_r,f_T,f_rr,f_rT,f_TT,f_rrr,f_rrT,f_rTT,f_TTT,s_r,s_e,s_rr,s_re,s_ee,"
        "T_r_e,T_e,p_r_e,p_e,iterations").split(",")

R = 461.526  # IF97 specific gas constant [J/(kg K)]
Tc = 647.096
pc = 22.064e6
rhoc = 322.0

_EXE: str | None = None


def exe() -> str:
    global _EXE
    if _EXE is None:
        cand = os.environ.get("IF97_EVAL")
        if not cand:
            root = pathlib.Path(__file__).resolve().parents[2]
            for b in ("build", "build-gcc", "build-clang"):
                p = root / b / "src" / "eos" / "if97_eval"
                if p.exists():
                    cand = str(p)
                    break
        if not cand or not pathlib.Path(cand).exists():
            raise RuntimeError("if97_eval not found: build target if97_eval or set IF97_EVAL")
        _EXE = cand
    return _EXE


def _run(args, x, y=None) -> dict:
    x = np.atleast_1d(np.asarray(x, dtype=float))
    lines = []
    if y is None:
        lines = [f"{a:.17g}" for a in x]
    else:
        y = np.broadcast_to(np.asarray(y, dtype=float), x.shape)
        lines = [f"{a:.17g} {b:.17g}" for a, b in zip(x, y)]
    out = subprocess.run([exe(), *args, "--stdin"] if args[0] not in ("sat", "tsat") else [exe(), args[0]],
                         input="\n".join(lines) + "\n", capture_output=True, text=True, check=True).stdout
    rows = out.strip().split("\n")
    hdr = rows[0].split(",")
    data = [r.split(",") for r in rows[1:]]
    res = {}
    for k, name in enumerate(hdr):
        col = [r[k] for r in data]
        if name in ("status", "validity", "equation"):
            res[name] = np.array(col)
        else:
            res[name] = np.array([float(v) if v not in ("", "nan") else np.nan for v in col])
    return res


EQ = {"1": "1", "2": "2", "2m": "2m", "3": "3"}


def eval_rhoT(eq: str, rho, T) -> dict:
    """Equation `eq` at (rho, T); returns all if97_eval columns."""
    return _run([EQ[eq], "rhoT"], rho, T)


def eval_pT(eq: str, p, T) -> dict:
    return _run([EQ[eq], "pT"], p, T)


def sat_T(T) -> dict:
    """Saturation states at T (regions 1/2 below 623.15 K, region 3 above)."""
    return _run(["sat"], T)


def tsat(p) -> np.ndarray:
    return _run(["tsat"], p)["Tsat"]


def f_jet(res: dict, m: int = 3) -> Jet:
    """Helmholtz jet f(rho, T) at the evaluated states."""
    d = {(0, 0): res["f"], (1, 0): res["f_r"], (0, 1): res["f_T"], (2, 0): res["f_rr"],
         (1, 1): res["f_rT"], (0, 2): res["f_TT"], (3, 0): res["f_rrr"], (2, 1): res["f_rrT"],
         (1, 2): res["f_rTT"], (0, 3): res["f_TTT"]}
    return Jet.from_partials(d, m)


def props(res: dict) -> dict:
    """Property dict in the naming of the table builder (e = specific internal energy)."""
    out = {k: res[k] for k in ("rho", "T", "p", "s", "g", "f", "cv", "cp", "dpdrho_T", "dpdT_rho")}
    out["e"] = res["u"]
    out["c2"] = res["w2"]
    out["validity"] = res["validity"]
    out["status"] = res["status"]
    out["_raw"] = res
    return out


def _check(res: dict, what: str) -> dict:
    bad = res["status"] != "ok"
    if bad.any():
        k = int(np.argmax(bad))
        raise RuntimeError(f"if97_eval failed for {what} at ({res['x'][k]}, {res['y'][k]}): {res['status'][k]}")
    return props(res)


def region_pT(eq: str, p, T) -> dict:
    return _check(eval_pT(eq, p, T), f"eq {eq} (p,T)")


def region_rhoT(eq: str, rho, T) -> dict:
    res = eval_rhoT(eq, rho, T)
    out = _check(res, f"eq {eq} (rho,T)")
    if np.max(np.abs(out["rho"] / np.asarray(rho, float) - 1)) > 1e-12:
        raise RuntimeError("rho(p,T) inversion not converged to rounding")
    out["rho"] = np.asarray(rho, float).ravel().copy()   # the requested density (round trip <= 1e-12)
    return out


def region_rhoe(eq: str, rho, e) -> dict:
    res = _run([EQ[eq], "rhoe"], rho, e)
    out = _check(res, f"eq {eq} (rho,e)")
    e = np.asarray(e, float)
    if np.max(np.abs(out["e"] - e) / (np.abs(e) + out["cv"] * out["T"])) > 1e-12:
        raise RuntimeError("T(rho,e) inversion not converged to rounding")
    return out


def psat(T) -> np.ndarray:
    """Region-4 saturation pressure (release eq. 30), also evaluated slightly below 273.15 K."""
    return _run(["sat"], T)["psat"]

# SPDX-License-Identifier: MIT
"""Verification of surrogate tables against the IF97 reference (T3 section 7 tolerance rows,
section 11.1 common state sets), extension sweeps (T3 D10.1, P10.2) and conformance vectors."""
from __future__ import annotations

import numpy as np

import cheb
import if97src as S
import layout as LY
from jets import Jet
from model import EXTENDED, IN_TABLE, INVALID, ORDER, Phase, props_A, props_B

DT_SAT_TARGET = 0.35e-3                  # K (T3 section 7)
TOL = dict(T=1e-3, p_rel=1e-6, c2_rel=1e-4, cv_rel=1e-4)   # T3 section 7 rows
D3_PROVISIONAL = 5e-2                    # T3 nabla c^2 row: provisional, reported only


# -------------------------------------------------------------------- reference quantities
def ref_quantities(st: dict) -> dict:
    """Exact reference values incl. the T3 third-derivative quantities (c^2)_rho|e, (c^2)_e from the
    order-3 Helmholtz jet returned by if97_eval (no differencing)."""
    raw = st["_raw"]
    F = S.f_jet(raw, 3)
    rho, T = raw["rho"], raw["T"]
    rj, Tj = Jet.var(rho, 0, 3), Jet.var(T, 1, 3)
    p = rj * rj * F.deriv(0)
    e = F - Tj * F.deriv(1)
    cv = -(Tj * F.deriv(1).deriv(1))
    c2 = p.deriv(0) + Tj * p.deriv(1) * p.deriv(1) / (rj * rj * cv)
    er = e.d(1, 0)
    cv0 = cv.val()
    out = {k: np.asarray(st[k], float) for k in ("rho", "T", "p", "e", "s", "f", "g", "cv", "c2", "dpdrho_T")}
    out["c2_r"] = c2.d(1, 0) - c2.d(0, 1) * er / cv0
    out["c2_e"] = c2.d(0, 1) / cv0
    out["c2_check"] = c2.val()
    return out


def ds_fg(T):
    T = np.clip(np.asarray(T, float), 273.16, LY.T_TOP1)
    ps = S.psat(T)
    return S.region_pT("2", ps, T)["s"] - S.region_pT("1", ps, T)["s"]


_TOLG = {}


def tol_g(T):
    """|dg| <= (s_v - s_l)(T) dT_target / 2 (T3 section 7), interpolated from a fine table."""
    if "tab" not in _TOLG:
        Tt = np.linspace(273.16, LY.T_TOP1, 1500)
        _TOLG["tab"] = (Tt, 0.5 * ds_fg(Tt) * DT_SAT_TARGET)
    Tt, gt = _TOLG["tab"]
    return np.interp(np.asarray(T, float), Tt, gt)


def sample_claimed(name: str, n: int, rng) -> dict:
    """Exact IF97 states of the claimed domain served by patch `name` (interior, edges, corners);
    the same states for both candidates (T3 section 11.1)."""
    fr, uu = rng.uniform(0, 1, n), rng.uniform(0, 1, n)
    k = n // 8
    fr[:k], fr[k:2 * k] = 0.0, 1.0
    uu[2 * k:3 * k], uu[3 * k:4 * k] = 0.0, 1.0
    fr[4 * k:4 * k + 4], uu[4 * k:4 * k + 4] = (0, 0, 1, 1), (0, 1, 0, 1)
    if name in ("L1a", "L1b"):
        lo, hi = (273.16, LY.T_L_SPLIT[0]) if name == "L1a" else (LY.T_L_SPLIT[1], LY.T_BL[0])
        T = lo + uu * (hi - lo)
        pl = LY.p_lo_liquid(T)
        st = S.region_pT("1", pl + fr * (LY.P_HI - pl), T)
    elif name in ("V2a", "V2b"):
        lo, hi = (LY.RHO_V_LO, LY.RHO_V_SPLIT[0]) if name == "V2a" else (LY.RHO_V_SPLIT[1], LY.RHO_BL[0])
        rho = np.clip(np.exp(np.log(lo) + uu * np.log(hi / lo)), lo, hi)
        Tl = LY.vapour_T_low(rho)
        st = S.region_rhoT("2", rho, Tl + fr * (LY.T_V_HI - Tl))
    else:
        lo, hi = (LY.RHO_BL[1], LY.RHOC) if name == "R3V" else (LY.RHOC, LY.RHO3_L[1])
        rho, T = lo + uu * (hi - lo), LY.T_TOP1 + fr * (650.0 - LY.T_TOP1)
        st = S.region_rhoT("3", rho, T)
        if name == "R3L":
            Tq = np.minimum(st["T"], LY.TC - 1e-9)
            plo = np.where(st["T"] < LY.TC, LY.p_lo_liquid(Tq), -np.inf)
            m = (st["rho"] >= LY.RHOC) & (st["dpdrho_T"] > 0) & (st["p"] <= LY.P_HI) & (st["p"] >= plo)
        else:
            m = st["dpdrho_T"] > 0
        st = {k_: (v[m] if isinstance(v, np.ndarray) else v) for k_, v in st.items()}
        st["_raw"] = {k_: v[m] for k_, v in st["_raw"].items()}
    return ref_quantities(st)


def evaluate(ph: Phase, ref: dict) -> dict:
    """Candidate outputs at the reference input (rho, e); (B) by its inner Newton from T + 1 K."""
    if ph.kind == "A":
        return props_A(ph, ref["rho"], ref["e"])
    return props_B(ph, ref["rho"], ref["e"], ref["T"] + 1.0)


def errors(pr: dict, ref: dict, kind: str) -> dict:
    rho = ref["rho"]
    with np.errstate(invalid="ignore"):
        d3 = np.maximum(np.abs(pr["c2_r"] - ref["c2_r"]) * rho,
                        np.abs(pr["c2_e"] - ref["c2_e"]) * ref["cv"] * ref["T"]) / ref["c2"]
    pot_ref = ref["s"] if kind == "A" else ref["f"]
    out = dict(npts=int(rho.size),
               psi=np.max(np.abs(pr["pot"] - pot_ref)),
               T=np.max(np.abs(pr["T"] - ref["T"])),
               p_rel=np.max(np.abs(pr["p"] - ref["p"]) / (rho * ref["c2"])),
               c2_rel=np.max(np.abs(pr["c2"] / ref["c2"] - 1)),
               cv_rel=np.max(np.abs(pr["cv"] / ref["cv"] - 1)),
               g=np.max(np.abs(pr["g"] - ref["g"])),
               g_tol=np.max(np.abs(pr["g"] - ref["g"]) / tol_g(ref["T"])),
               d3=np.max(d3),
               not_in_table=int(np.sum(pr["status"] != IN_TABLE)))
    for k, v in list(out.items()):
        if isinstance(v, float) and not np.isfinite(v):
            out[k] = float("inf")
    return out


def meets(e: dict) -> bool:
    return bool(all(e[k] <= TOL[k] for k in TOL) and e["g_tol"] <= 1.0 and e["not_in_table"] == 0)


def tails(P) -> tuple:
    c = np.abs(P.c)
    big = c.max()
    return float(c[-4:, :].max() / big), float(c[:, -4:].max() / big)


def w_min(P) -> float:
    uu = np.linspace(-1, 1, 4001)
    m = float(np.min(cheb.val1(P.w, uu)))
    dd = np.linspace(-1, 1, 401)
    for s in (-1, 1):
        m = min(m, float(np.min(cheb.val1(P.w_ext[s], dd))))
    return m


# -------------------------------------------------------------------- blend zones (T3 R9.6, M5)
def blend_states(ph_name: str, band: int, n: int, rng) -> dict:
    """IF97 states inside blend band `band` of a phase (claimed domain only)."""
    fr, uu = rng.uniform(0, 1, n), rng.uniform(0, 1, n)
    if ph_name == "liquid":
        lo, hi = (LY.T_L_SPLIT if band == 0 else LY.T_BL)
        T = lo + uu * (hi - lo)
        pl = LY.p_lo_liquid(T)
        st = S.region_pT("1", pl + fr * (LY.P_HI - pl), T)
    else:
        lo, hi = (LY.RHO_V_SPLIT if band == 0 else LY.RHO_BL)
        rho = np.clip(np.exp(np.log(lo) + uu * np.log(hi / lo)), lo, hi)
        Tl = LY.vapour_T_low(rho)
        Th = LY.T_V_HI if band == 0 else 650.0
        st = S.region_rhoT("2", rho, Tl + fr * (Th - Tl))
    return ref_quantities(st)


def blend_report(ph: Phase, n: int, rng) -> list:
    rows = []
    for b in range(len(ph.bands)):
        ref = blend_states(ph.name, b, n, rng)
        pr = evaluate(ph, ref)
        with np.errstate(invalid="ignore"):
            dpdrho_T = pr["p_r"] - pr["p_e"] * pr["T_r"] / pr["T_e"]
            stable = (pr["cv"] > 0) & (dpdrho_T > 0) & (pr["c2"] > 0)
        e = errors(pr, ref, ph.kind)
        row = dict(band=b, lo=float(ph.bands[b][0]), hi=float(ph.bands[b][1]), npts=e["npts"], T=e["T"],
                   p_rel=e["p_rel"], c2_rel=e["c2_rel"], cv_rel=e["cv_rel"],
                   stable=int(np.sum(stable)), invalid=int(np.sum(pr["status"] == INVALID)))
        if b == len(ph.bands) - 1:
            # transition band: mismatch of the two IF97 equations at the same (rho, e), for comparison
            alt = ref_quantities(S.region_rhoe("3", ref["rho"], ref["e"]))
            row["if97_mismatch_T"] = float(np.max(np.abs(alt["T"] - ref["T"])))
            row["if97_mismatch_c2_rel"] = float(np.max(np.abs(alt["c2"] / ref["c2"] - 1)))
            row["if97_mismatch_cv_rel"] = float(np.max(np.abs(alt["cv"] / ref["cv"] - 1)))
        rows.append(row)
    return rows


# -------------------------------------------------------------------- extension sweep (T3 P10.2)
def _phys_ext(P, X, u):
    A, W, _, _ = P.curves(u)
    s = A[0] + X * W[0]
    p = P.u0 + P.hu * u
    t, z = (s, p) if P.shear == "d" else (p, s)
    return (np.exp(t) if P.dens == "log" else t), z


def extension_sweep(P, kind: str, nray: int = 9) -> dict:
    """Along the 4 edges and 4 corners of a patch: C^3 continuity of the potential's 3-jet in (rho, z)
    across the table boundary, status pattern, boundedness, invalid beyond d_max."""
    rel_jump, n_ext, n_inv_beyond, bounded = 0.0, 0, 0, True
    h = 2e-7
    tt = np.linspace(-0.95, 0.95, nray)
    dirs = []
    for sx in (-1, 1):
        dirs.append((np.full(nray, float(sx)), tt, (sx, 0)))
    for su in (-1, 1):
        dirs.append((tt, np.full(nray, float(su)), (0, su)))
    for sx in (-1, 1):
        for su in (-1, 1):
            dirs.append((np.array([float(sx)]), np.array([float(su)]), (sx, su)))
    for X0, u0, (sx, su) in dirs:
        stepX, stepu = sx * P.dX, su * P.du
        # continuity: just inside vs just outside the edge (scaled step)
        inside = _phys_ext(P, X0 - h * sx, u0 - h * su)
        outside = _phys_ext(P, X0 + h * sx, u0 + h * su)
        Ji, si = P.jet(kind, *inside)
        Jo, so = P.jet(kind, *outside)
        if not (np.all(si == IN_TABLE) and np.all(so == EXTENDED)):
            raise AssertionError(f"{P.name}: unexpected status at edge {(sx, su)}")
        for i in range(4):
            for j in range(4 - i):
                a, b = Ji.d(i, j), Jo.d(i, j)
                scale = np.max(np.abs(a)) + 1e-300
                rel_jump = max(rel_jump, float(np.max(np.abs(a - b)) / scale))
        # through the extension out to d_max, and beyond it
        for f in np.linspace(0.05, 0.999, 12):
            pt = _phys_ext(P, X0 + f * stepX, u0 + f * stepu)
            J, st = P.jet(kind, *pt)
            n_ext += int(np.sum(st == EXTENDED))
            if np.any(st != EXTENDED) or not np.all(np.isfinite(J.c)):
                raise AssertionError(f"{P.name}: extension point not extended/finite at {(sx, su)}, f={f}")
        for sxp, sup in ((sx, su),):
            key = (sxp, sup)
            l1 = np.sum(np.abs(P.pieces[key]))
            Xs = X0 + 0.999 * stepX
            us = u0 + 0.999 * stepu
            side_u = np.where(us > 1, 1, np.where(us < -1, -1, 0))
            D, _ = P.ref_derivs(np.atleast_1d(Xs).astype(float), np.atleast_1d(us).astype(float),
                                np.atleast_1d(side_u), np.ones(np.size(us), bool))
            bounded &= bool(np.all(np.abs(D[0, 0]) <= l1 * (1 + 1e-12)))
        # beyond d_max: invalid (the band curves are not evaluated past du)
        X1 = X0 + 1.02 * stepX if sx else X0
        u1 = u0 + 1.02 * stepu if su else u0
        if su:
            # u beyond the declared range: build the physical point with the curves at the edge of
            # the declared range (any z with u beyond is invalid regardless of X)
            pr = P.u0 + P.hu * u1
            A, W, _, _ = P.curves(np.clip(u1, -1 - P.du, 1 + P.du))
            s = A[0] + np.clip(X1, -1, 1) * W[0]
            t, z = (s, pr) if P.shear == "d" else (pr, s)
            pt = ((np.exp(t) if P.dens == "log" else t), z)
        else:
            pt = _phys_ext(P, X1, u1)
        _, st = P.jet(kind, *pt)
        if np.any(st != INVALID):
            raise AssertionError(f"{P.name}: point beyond d_max not invalid at {(sx, su)}")
        n_inv_beyond += int(np.sum(st == INVALID))
    return dict(rel_jump=rel_jump, n_extended=n_ext, n_invalid_beyond=n_inv_beyond, bounded=bounded)


# -------------------------------------------------------------------- conformance vectors
def check_vectors(ph: Phase, rng, n_random: int = 6) -> list:
    """(rho, z, status, jet10) for pure zones, blend zones, each patch's edges/corners in the
    extension, and invalid states."""
    pts = []
    for P in ph.patches:
        X = rng.uniform(-0.9, 0.9, n_random)
        u = rng.uniform(-0.9, 0.9, n_random)
        pts += list(zip(*P.to_phys(X, u)))
        for X0, u0 in ((1.3, 0.2), (-1.2, -0.4), (0.1, 1.1), (-0.3, -1.05), (1.2, 1.1), (-1.1, 1.05),
                       (1.4, -1.1), (-1.5, -1.1)):
            Xs = np.clip(X0, -1 - 0.5 * P.dX, 1 + 0.5 * P.dX)
            us = np.clip(u0, -1 - 0.5 * P.du, 1 + 0.5 * P.du)
            rr, zz = _phys_ext(P, np.array([Xs]), np.array([us]))
            pts.append((float(rr[0]), float(zz[0])))
    out = list(pts)
    for (lo, hi) in ph.bands:
        for f in (0.1, 0.5, 0.9):
            zeta = lo + f * (hi - lo)
            for Q in ph.patches:
                # find X=0 point of patch Q at this zeta if zeta is its primary coordinate
                if (ph.coord == "z") == (Q.shear == "d"):
                    u = (zeta - Q.u0) / Q.hu
                    if abs(u) <= 1:
                        rr, zz = Q.to_phys(np.array([0.3]), np.array([u]))
                        out.append((float(rr[0]), float(zz[0])))
                        break
    out += [(-1.0, 300.0), (float("nan"), 1.0), (1e6, 1e9)]
    rho = np.array([o[0] for o in out])
    z = np.array([o[1] for o in out])
    J, st = ph.jet(rho, z)
    vecs = []
    for k in range(rho.size):
        jet = [J.d(i, j)[k] for i, j in ((0, 0), (1, 0), (0, 1), (2, 0), (1, 1), (0, 2), (3, 0), (2, 1), (1, 2),
                                          (0, 3))]
        if st[k] == INVALID:
            jet = [float("nan")] * 10
        if not np.isfinite(rho[k]):
            continue
        vecs.append((rho[k], z[k], int(st[k]), np.array(jet)))
    return vecs


def join_check(P, n: int = 41) -> float:
    """Exact C^r join of the stored pieces in reference coordinates: for every edge and corner, all
    derivatives d^i_X d^j_u (i, j <= r) of the extension piece at distance 0 equal those of the
    adjacent piece on the boundary. Returns the largest deviation relative to the largest magnitude
    of that derivative along the boundary (rounding level expected)."""
    worst = 0.0
    tt = cheb.cgl(n)
    for sx in (-1, 0, 1):
        for su in (-1, 0, 1):
            if sx == 0 and su == 0:
                continue
            G = P.pieces[sx, su]
            # neighbour towards the table: reduce one extended direction at a time
            for nx, nu in ((0, su), (sx, 0)):
                if (nx, nu) == (sx, su):
                    continue
                H = P.pieces[nx, nu]
                # boundary points: extended coordinate at lambda = -1 (d = 0) in G, at +-1 in H
                redx, redu = bool(sx and not nx), bool(su and not nu)
                lx_g = np.full(n + 1, -1.0) if redx else tt
                lx_h = np.full(n + 1, float(sx)) if redx else tt
                lu_g = np.full(n + 1, -1.0) if redu else tt
                lu_h = np.full(n + 1, float(su)) if redu else tt
                fxg = 2 * sx / P.dX if sx else 1.0
                fug = 2 * su / P.du if su else 1.0
                fxh = 2 * nx / P.dX if nx else 1.0
                fuh = 2 * nu / P.du if nu else 1.0
                for i in range(ORDER + 1):
                    for j in range(ORDER + 1):
                        a = cheb.val2(cheb.der2(G, i, j), lx_g, lu_g) * fxg ** i * fug ** j
                        b = cheb.val2(cheb.der2(H, i, j), lx_h, lu_h) * fxh ** i * fuh ** j
                        sc = max(np.max(np.abs(a)), np.max(np.abs(b)), 1e-300)
                        worst = max(worst, float(np.max(np.abs(a - b)) / sc))
    return worst

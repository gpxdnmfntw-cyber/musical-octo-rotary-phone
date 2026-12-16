#pragma once
// (2c) Gibbs equality at the saturation line for a (liquid, vapour) surrogate pair, against the
// documented inconsistency of IF97 itself (release Table 44), and the reproduction of Table 44 by
// the IF97 equations (the floor that no surrogate pair can be expected to beat).
//
// Method (T3 P7.3). At temperature T and p_s(T) from Eq. (30) (region 4) each surrogate is solved
// for (rho,e) with T(rho,e)=T, p(rho,e)=p_s by Newton on its own Jacobian entries. Then
//   Dg = g_l - g_v  (35c),   p* = p_s - Dg/(v_l - v_v),   T* = T - Dg/(s_v - s_l)
// are the pressure / temperature of the Maxwell line of the surrogate pair (first-order, exact to
// O(Dg^2)). For IF97 itself the same Dg is the quantity of Table 44.
// Limits: |Dg_surr - Dg_IF97| <= g_abs(l) + g_abs(v) (the claims are defined at fixed (p,T));
// the pressure / temperature shifts relative to Eq. (30) / (31) are bounded by the IF97 Maxwell-line
// shift at the same T plus the claim propagated through the same formulas.

#include <algorithm>
#include <cmath>
#include <map>
#include <optional>
#include <string>
#include <vector>

#include "release.hpp"

namespace stdg::eos::verify {

/// Newton on the surrogate: find (rho,e) with T and p given, starting at (rho0,e0).
template <EosSurrogate S>
[[nodiscard]] std::optional<EosPoint> solve_Tp(const S& sur, double T, double p, double rho0, double e0) {
  double rho = rho0, e = e0;
  EosPoint o;
  // convergence to the declared evaluation round-off of the surrogate (10 x consistency_rel, at least 1e-14)
  const double tol = std::max(1e-14, 10.0 * sur.claimed().consistency_rel);
  for (int it = 0; it < 60; ++it) {
    o = sur.evaluate(rho, e);
    if (o.status == Status::invalid) return std::nullopt;
    const double FT = (o.T - T) / T, Fp = (o.p - p) / std::max(std::abs(p), 1.0);
    if (std::abs(FT) < tol && std::abs(Fp) < tol) return o;
    // J = [[T_rho/T, T_e/T],[p_rho/pn, p_e/pn]]
    const double pn = std::max(std::abs(p), 1.0);
    const double a = o.T_rho / T, b = o.T_e / T, c = o.p_rho / pn, d = o.p_e / pn;
    const double det = a * d - b * c;
    if (!std::isfinite(det) || det == 0.0) return std::nullopt;
    double dr = (d * FT - b * Fp) / det, de = (-c * FT + a * Fp) / det;
    // damp so that rho stays positive and steps stay modest
    double lam = 1.0;
    while (rho - lam * dr <= 0.0 || std::abs(lam * dr) > 0.25 * rho) lam *= 0.5;
    rho -= lam * dr;
    e -= lam * de;
  }
  return std::nullopt;
}

struct SatRow {
  double T = 0, ps = 0, Dg = 0, dp_rel = 0, dT_rel = 0;
};

template <EosSurrogate S>
[[nodiscard]] std::vector<SatRow> saturation_rows(const S& liq, const S& vap, const std::vector<double>& Ts,
                                                  int* failures) {
  std::vector<SatRow> rows;
  for (double T : Ts) {
    const double ps = if97ns::psat(T);
    const auto tl = truth_pT("liquid", ps * (1.0 + 1e-9), T), tv = truth_pT("vapour", ps * (1.0 - 1e-9), T);
    if (!tl || !tv) {
      if (failures) ++*failures;
      continue;
    }
    const auto ol = solve_Tp(liq, T, ps, tl->pt.rho, tl->pt.e), ov = solve_Tp(vap, T, ps, tv->pt.rho, tv->pt.e);
    if (!ol || !ov) {
      if (failures) ++*failures;
      continue;
    }
    SatRow r;
    r.T = T;
    r.ps = ps;
    r.Dg = ol->g - ov->g;
    const double vl = 1.0 / ol->rho, vv = 1.0 / ov->rho;
    r.dp_rel = -r.Dg / (vl - vv) / ps;
    r.dT_rel = -r.Dg / (ov->s - ol->s) / T;
    rows.push_back(r);
  }
  return rows;
}

/// IF97's own Dg(T) at p_s (Table 44 quantity) for the 3 fitted pairs of equations.
inline void check_table44_if97(const std::map<std::string, double>& sc, Report& rep) {
  const If97Reference L("liquid"), V("vapour");
  std::vector<double> Ts;
  for (int i = 0; i < 400; ++i) Ts.push_back(273.16 + (646.0 - 273.16) * i / 399.0);
  int fail = 0;
  const auto rows = saturation_rows(L, V, Ts, &fail);
  double mg_lo = 0, mg_hi = 0, mp_lo = 0, mp_hi = 0, mT_lo = 0, mT_hi = 0;
  for (const auto& r : rows) {
    const bool lo = r.T <= 623.15;
    (lo ? mg_lo : mg_hi) = std::max(lo ? mg_lo : mg_hi, std::abs(r.Dg));
    (lo ? mp_lo : mp_hi) = std::max(lo ? mp_lo : mp_hi, 100.0 * std::abs(r.dp_rel));
    (lo ? mT_lo : mT_hi) = std::max(lo ? mT_lo : mT_hi, 100.0 * std::abs(r.dT_rel));
  }
  // The release prints 2-4 significant digits: allow the rounding of the last printed digit.
  auto lim = [&](const char* key, double scale) { return sc.at(key) * scale; };
  rep.add("release.table44_dg_le623", "release",
          "max |g_l-g_v| [J/kg] on 273.16..623.15 K from IF97 (reference path) vs Table 44 (0.012 kJ/kg, 2 sig. digits: limit 0.0125 kJ/kg)",
          mg_lo, lim("T44.g.le623_max", 1000.0) * (1.0 + 0.5 / 12.0), std::to_string(rows.size()) + " temperatures, " + std::to_string(fail) + " failures");
  rep.add("release.table44_dg_ge623", "release",
          "max |g_l-g_v| [J/kg] on 623.15..646 K (Eq. 28) vs Table 44 (0.002 kJ/kg; limit includes 0.5 printed unit, the grid ends at 646 K < Tc)",
          mg_hi, lim("T44.g.ge623_max", 1000.0) * (1.0 + 0.5 / 2.0));
  rep.add("release.table44_ps_le623", "release", "max Maxwell-line |dp_s|/p_s [%] on T <= 623.15 K vs Table 44 (0.0069 %; limit +0.5 printed unit)",
          mp_lo, lim("T44.ps_pct.le623_max", 1.0) * (1.0 + 0.5e-4 / 0.0069), "first-order p* = p_s - Dg/(v_l - v_v)");
  rep.add("release.table44_ps_ge623", "release", "same for 623.15..646 K vs Table 44 (0.0026 %)",
          mp_hi, lim("T44.ps_pct.ge623_max", 1.0) * (1.0 + 0.5e-4 / 0.0026));
  rep.add("release.table44_Ts_le623", "release", "max Maxwell-line |dT_s|/T_s [%] on T <= 623.15 K vs Table 44 (0.0006 %)",
          mT_lo, lim("T44.Ts_pct.le623_max", 1.0) * (1.0 + 0.5e-4 / 0.0006));
  rep.add("release.table44_Ts_ge623", "release", "same for 623.15..646 K vs Table 44 (0.0003 %)",
          mT_hi, lim("T44.Ts_pct.ge623_max", 1.0) * (1.0 + 0.5e-4 / 0.0003));
}

template <EosSurrogate S>
void check_saturation(const S& liq, const S& vap, Report& rep) {
  const ClaimedErrors cl = liq.claimed(), cv = vap.claimed();
  const If97Reference L("liquid"), V("vapour");
  std::vector<double> Ts;
  const double lo = std::max(liq.domain().T_lo, vap.domain().T_lo), hi = std::min(liq.domain().T_hi, 646.0);
  for (int i = 0; i < 60; ++i) Ts.push_back(lo + (hi - lo) * i / 59.0);
  int fail = 0, failr = 0;
  const auto rs = saturation_rows(liq, vap, Ts, &fail);
  const auto rr = saturation_rows(L, V, Ts, &failr);
  double r_dg = 0, r_p = 0, r_T = 0;
  const double gl = cl.g_abs + cv.g_abs;
  for (std::size_t i = 0; i < rs.size() && i < rr.size(); ++i) {
    r_dg = std::max(r_dg, std::abs(rs[i].Dg - rr[i].Dg) / gl);
    // claim propagated through p* and T*: |d p*|/p <= gl / (|v_v - v_l| p_s) etc. -- use the IF97 volumes
    const auto tl = truth_pT("liquid", rs[i].ps * (1 + 1e-9), rs[i].T), tv = truth_pT("vapour", rs[i].ps * (1 - 1e-9), rs[i].T);
    if (!tl || !tv) continue;
    const double dv = 1.0 / tv->pt.rho - 1.0 / tl->pt.rho, dsg = tv->pt.s - tl->pt.s;
    const double lim_p = std::abs(rr[i].dp_rel) + gl / (dv * rs[i].ps);
    const double lim_T = std::abs(rr[i].dT_rel) + gl / (dsg * rs[i].T);
    r_p = std::max(r_p, std::abs(rs[i].dp_rel) / lim_p);
    r_T = std::max(r_T, std::abs(rs[i].dT_rel) / lim_T);
  }
  const std::string note = std::to_string(rs.size()) + " temperatures, " + std::to_string(fail) + " solve failures";
  rep.add_flag("saturation.solvable", "consistency", "surrogate (rho,e) found for (T, p_s(T)) at every temperature of the grid", fail == 0, fail, note);
  rep.add("saturation.dg", "consistency",
          "|(g_l-g_v)_surrogate - (g_l-g_v)_IF97| at (T, p_s) over (g_abs of liquid + vapour): Gibbs equality at saturation within the documented IF97 inconsistency; limit 1",
          r_dg, 1.0, note);
  rep.add("saturation.ps", "consistency",
          "|p*-p_s|/p_s of the surrogate pair over (IF97 Maxwell shift at the same T + claim propagated); limit 1", r_p, 1.0, note);
  rep.add("saturation.Ts", "consistency",
          "|T*-T|/T of the surrogate pair over (IF97 Maxwell shift + claim propagated), P7.3; limit 1", r_T, 1.0, note);
}

}  // namespace stdg::eos::verify

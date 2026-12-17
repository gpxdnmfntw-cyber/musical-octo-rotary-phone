#pragma once
// (6) IAPWS release check values and the release's documented inconsistencies (Tables 43, 44).
// The data files are extracted from the official release by tools/eos_verify/extract_release_values.py
// into the build tree (D30: not committed; CMake option STDG_IAPWS_R7_97_PDF). Without them the
// release.* checks are skipped and the report carries the note `release_skipped`.

#include <algorithm>
#include <cmath>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

#include "checks.hpp"

namespace stdg::eos::verify {

/// Both release files present in `dir`.
[[nodiscard]] inline bool release_data_available(const std::string& dir) {
  return std::ifstream(dir + "/iapws_r7_97_states.csv").good() && std::ifstream(dir + "/iapws_r7_97_scalars.csv").good();
}
[[nodiscard]] inline std::string release_skip_reason(const std::string& dir) {
  return "release.* checks skipped: no IAPWS R7-97 values in " + dir +
         " (D30: not committed; configure with -DSTDG_IAPWS_R7_97_PDF=<official PDF> to extract them)";
}

struct ReleaseState {
  std::string table;
  int region = 0;
  double T = 0, p_MPa = 0, rho = 0, v = 0, h = 0, u = 0, s = 0, cp = 0, w = 0;
  bool has_p = false, has_rho = false, has_v = false;
};

[[nodiscard]] inline std::vector<ReleaseState> load_release_states(const std::string& path) {
  std::ifstream in(path);
  std::vector<ReleaseState> out;
  std::string line;
  while (std::getline(in, line)) {
    if (line.empty() || line[0] == '#' || line.rfind("table", 0) == 0) continue;
    std::vector<std::string> f;
    std::stringstream ss(line);
    std::string tok;
    while (std::getline(ss, tok, ',')) f.push_back(tok);
    while (f.size() < 11) f.emplace_back();
    ReleaseState r;
    r.table = f[0];
    r.region = std::stoi(f[1]);
    r.T = std::stod(f[2]);
    if (!f[3].empty()) { r.p_MPa = std::stod(f[3]); r.has_p = true; }
    if (!f[4].empty()) { r.rho = std::stod(f[4]); r.has_rho = true; }
    if (!f[5].empty()) { r.v = std::stod(f[5]); r.has_v = true; }
    r.h = std::stod(f[6]);
    r.u = std::stod(f[7]);
    r.s = std::stod(f[8]);
    r.cp = std::stod(f[9]);
    r.w = std::stod(f[10]);
    if (!r.has_rho && r.has_v) r.rho = 1.0 / r.v;
    out.push_back(r);
  }
  return out;
}

[[nodiscard]] inline std::map<std::string, double> load_release_scalars(const std::string& path) {
  std::ifstream in(path);
  std::map<std::string, double> out;
  std::string line;
  while (std::getline(in, line)) {
    if (line.empty() || line[0] == '#' || line.rfind("key", 0) == 0) continue;
    const auto c = line.rfind(',');
    out[line.substr(0, c)] = std::stod(line.substr(c + 1));
  }
  return out;
}

/// The release prints 9 significant digits: half a unit in the 9th digit.
[[nodiscard]] inline double ulp9(double x) {
  const double e = std::floor(std::log10(std::abs(x)));
  return 0.5 * std::pow(10.0, e - 8.0);
}

/// Release verification of the IF97 implementation itself (reference path, evaluate_pT /
/// evaluate_rhoT with the equation of the table): v, h, u, s, c_p, w (and p) to the 9th printed digit,
/// psat(T), Tsat(p), the B23 point.
inline void check_release_if97(const std::vector<ReleaseState>& rows, const std::map<std::string, double>& sc,
                               Report& rep) {
  double worst = 0.0;  // in units of ulp9
  int n = 0;
  auto upd = [&](double got, double want) { worst = std::max(worst, std::abs(got - want) / ulp9(want)); };
  for (const auto& r : rows) {
    const if97ns::Equation eq = r.region == 1 ? if97ns::Equation::region1
                               : r.region == 2 ? if97ns::Equation::region2
                               : r.region == 6 ? if97ns::Equation::region2_meta
                               : r.region == 3 ? if97ns::Equation::region3
                                               : if97ns::Equation::region5;
    Expected<if97ns::State, if97ns::Error> st = unexpected(if97ns::Error::invalid_input);
    if (r.region == 3) st = if97ns::evaluate_rhoT(eq, r.rho, r.T);
    else st = if97ns::evaluate_pT(eq, r.p_MPa * 1e6, r.T);
    if (!st) {
      worst = 1e99;
      continue;
    }
    ++n;
    const auto& pr = st->props;
    if (r.has_v) upd(pr.v, r.v);
    if (r.region == 3) upd(pr.p * 1e-6, r.p_MPa);
    upd(pr.h * 1e-3, r.h);
    upd(pr.u * 1e-3, r.u);
    upd(pr.s * 1e-3, r.s);
    upd(pr.cp * 1e-3, r.cp);
    upd(pr.w, r.w);
  }
  rep.add("release.states_if97", "release",
          "IF97 vs the 15 printed verification states of Tables 5, 15, 18, 33, 42 (v,h,u,s,cp,w,p): max error in units of half a unit in the 9th printed digit; limit 1 (rounds to the printed value)",
          worst, 1.0, std::to_string(n) + " states");
  double wp = 0.0;
  for (const auto& [k, v] : sc) {
    if (k.rfind("T35.psat_MPa.T=", 0) == 0) wp = std::max(wp, std::abs(if97ns::psat(std::stod(k.substr(15))) * 1e-6 - v) / ulp9(v));
    if (k.rfind("T36.Tsat_K.p_MPa=", 0) == 0) wp = std::max(wp, std::abs(if97ns::Tsat(std::stod(k.substr(17)) * 1e6) - v) / ulp9(v));
  }
  wp = std::max(wp, std::abs(if97ns::p_b23(sc.at("B23.T_K")) * 1e-6 - sc.at("B23.p_MPa")) / ulp9(sc.at("B23.p_MPa")));
  wp = std::max(wp, std::abs(if97ns::T_b23(sc.at("B23.p_MPa") * 1e6) - sc.at("B23.T_K")) / ulp9(sc.at("B23.T_K")));
  rep.add("release.saturation_b23_if97", "release",
          "psat(T) Table 35, Tsat(p) Table 36, B23 point (Eqs. 5 and 6): error in units of the 9th printed digit; limit 1",
          wp, 1.0);
}

/// The surrogate evaluated at the printed (rho,e) of every verification state inside its Domain:
/// status, T, p, s, w against the release values with limits = T3 §7 targets + the print rounding
/// (half unit of the 9th digit, propagated); c_p is reported (T3 §7 has no c_p row).
template <EosSurrogate S>
void check_release_surrogate(const S& sur, const std::vector<ReleaseState>& rows, Report& rep, const Targets& tg = {}) {
  const Domain dom = sur.domain();
  int used = 0, skipped = 0, not_in_table = 0;
  double r_T = 0, r_p = 0, r_s = 0, r_w = 0, r_cp = 0;
  for (const auto& r : rows) {
    const double p = r.p_MPa * 1e6;
    const double psat = r.T < if97ns::Tc ? if97ns::psat(r.T) : 1e300;
    const bool in = r.T >= dom.T_lo && r.T <= dom.T_hi && p <= dom.p_hi &&
                    (dom.phase == "liquid" ? (p >= psat && r.rho >= if97ns::rhoc)
                                           : (p >= dom.p_lo && p <= psat && r.rho <= if97ns::rhoc));
    if (!in) {
      ++skipped;
      continue;
    }
    const double e = r.u * 1e3;
    const EosPoint o = sur.evaluate(r.rho, e);
    if (o.status != Status::in_table) {
      ++not_in_table;
      continue;
    }
    ++used;
    // printed-digit rounding of the inputs: e (9 digits), rho (9 digits). The effect on every output
    // is taken from the surrogate itself: the largest change of the quantity over the four corners
    // of the rounding box (captures the nonlinearity near the critical point and the c_p condition).
    const double de = ulp9(r.u) * 1e3, dr = r.has_v ? r.rho * ulp9(r.v) / r.v : 0.0;
    double dT = 0, dp = 0, ds = 0, dw = 0, dcp = 0;
    const double w0 = std::sqrt(std::max(o.c2, 0.0));
    for (int sr : {-1, 1})
      for (int se : {-1, 1}) {
        const EosPoint q = sur.evaluate(r.rho + sr * dr, e + se * de);
        if (q.status != Status::in_table) continue;
        dT = std::max(dT, std::abs(q.T - o.T));
        dp = std::max(dp, std::abs(q.p - o.p));
        ds = std::max(ds, std::abs(q.s - o.s));
        dw = std::max(dw, std::abs(std::sqrt(std::max(q.c2, 0.0)) - w0));
        dcp = std::max(dcp, std::abs(cp_of(q) - cp_of(o)));
      }
    const double s_tg = g_target(r.T, tg) / r.T;  // the g row at fixed (p,T) is T |ds| (P7.3)
    r_T = std::max(r_T, std::abs(o.T - r.T) / (tg.T_abs + dT));
    r_p = std::max(r_p, std::abs(o.p - p) / (tg.p_rel_rhoc2 * o.rho * o.c2 + dp + ulp9(r.p_MPa) * 1e6));
    r_s = std::max(r_s, std::abs(o.s - r.s * 1e3) / (s_tg + ds + ulp9(r.s) * 1e3));
    const double w = w0;
    r_w = std::max(r_w, std::abs(w - r.w) / (0.5 * tg.c2_rel * r.w + ulp9(r.w) + dw));
    r_cp = std::max(r_cp, std::abs(cp_of(o) - r.cp * 1e3) / (r.cp * 1e3) - (ulp9(r.cp) * 1e3 + dcp) / (r.cp * 1e3));
  }
  const std::string note = std::to_string(used) + " states used, " + std::to_string(skipped) + " outside the Domain contract";
  rep.add("release.surrogate_T", "release", "T at the printed (rho,u) vs release T; ratio to the T3 §7 target (1 mK) + propagated print rounding; limit 1", r_T, 1.0, note);
  rep.add("release.surrogate_p", "release", "p vs release p; ratio to the T3 §7 target 1e-6 rho c^2 + print rounding; limit 1", r_p, 1.0, note);
  rep.add("release.surrogate_s", "release", "s vs release s; ratio to the g row / T (T3 §7, P7.3) + print rounding; limit 1", r_s, 1.0, note);
  rep.add("release.surrogate_w", "release", "sqrt(c^2) vs release w; ratio to half the T3 §7 c^2 target + print rounding; limit 1", r_w, 1.0, note);
  rep.report("release.surrogate_cp", "release", "c_p (from T_e, p_e, p_rho, T_rho) vs release c_p: max relative deviation beyond the print rounding (reported; T3 §7 has no c_p row)", std::max(r_cp, 0.0), note);
  rep.add("release.surrogate_in_table", "release", "release states inside the Domain contract that are not in_table; limit 0",
          not_in_table, 0.0, note);
}

}  // namespace stdg::eos::verify

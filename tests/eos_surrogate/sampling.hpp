#pragma once
// Independent samples of a phase domain and common numerical helpers of the suite.
//
// Samples are drawn in the (p,T) plane from a scrambled-free Halton sequence (bases 2,3,5): they
// are independent of any fit node set (the fits of L2-A use CGL nodes in patch coordinates) and
// reproducible. The truth state is computed by the IF97 route evaluate_pT, not by the (rho,e)
// inversion used by the reference surrogate.

#include <algorithm>
#include <cmath>
#include <limits>
#include <string>
#include <vector>

#include "if97_reference.hpp"

namespace stdg::eos::verify {

inline constexpr double eps = std::numeric_limits<double>::epsilon();

[[nodiscard]] inline double halton(unsigned long i, unsigned base) {
  double f = 1.0, r = 0.0;
  while (i > 0) {
    f /= static_cast<double>(base);
    r += f * static_cast<double>(i % base);
    i /= base;
  }
  return r;
}

struct Sample {
  double p = 0.0, T = 0.0;
  std::string cat;
  Truth truth;
};

/// Is (p,T) inside the declared domain of the phase (stable states only)?
[[nodiscard]] inline bool in_domain(const Domain& d, double p, double T, double rho) {
  if (T < d.T_lo || T > d.T_hi || p > d.p_hi) return false;
  const bool sub = T < if97ns::Tc;
  const double ps = sub ? if97ns::psat(T) : 1e300;
  if (d.phase == "liquid") return p >= ps && rho >= if97ns::rhoc;
  return p >= d.p_lo && (!sub || p <= ps) && (sub || rho <= if97ns::rhoc);
}

/// Categories: "bulk" (Halton in T and p), "sat" (within 1e-6..1e-1 relative pressure of
/// saturation on the stable side), "edge" (T or p on the declared limits, region boundaries
/// 623.15 K, 1073.15 K and B23 +-1e-3 relative).
[[nodiscard]] inline std::vector<Sample> make_samples(const Domain& d, std::size_t n_bulk,
                                                      std::size_t n_sat, std::size_t n_edge,
                                                      unsigned long offset = 0, std::size_t n_band = 0) {
  std::vector<Sample> out;
  const bool liquid = d.phase == "liquid";
  auto push = [&](double p, double T, const char* cat) {
    if (!(p > 0.0) || T < d.T_lo || T > d.T_hi) return;
    auto t = truth_pT(d.phase, p, T);
    if (!t) return;
    if (!in_domain(d, p, T, t->pt.rho)) return;
    if (!(t->cv > 0.0) || !(t->pt.c2 > 0.0)) return;
    Sample s;
    s.p = p;
    s.T = T;
    s.cat = cat;
    s.truth = *t;
    out.push_back(std::move(s));
  };
  auto p_range = [&](double T, double& lo, double& hi) {
    const bool sub = T < if97ns::Tc;
    if (liquid) {
      lo = sub ? if97ns::psat(T) : d.p_lo;
      hi = d.p_hi;
    } else {
      lo = d.p_lo;
      hi = sub ? std::min(d.p_hi, if97ns::psat(T)) : d.p_hi;
    }
  };
  unsigned long k = 1 + offset;
  while (out.size() < n_bulk && k < offset + 50 * n_bulk + 100) {
    const double T = d.T_lo + halton(k, 2) * (d.T_hi - d.T_lo);
    const double u = halton(k, 3);
    double lo, hi;
    p_range(T, lo, hi);
    ++k;
    if (!(hi > lo)) continue;
    const double p = liquid ? lo + u * (hi - lo) : std::exp(std::log(lo) + u * (std::log(hi) - std::log(lo)));
    push(p, T, "bulk");
  }
  std::size_t have = out.size();
  k = 1 + offset;
  while (out.size() < have + n_sat && k < offset + 200 * n_sat + 100) {
    const double T = d.T_lo + halton(k, 2) * (std::min(d.T_hi, if97ns::Tc - 1e-3) - d.T_lo);
    const double dec = 1.0e-6 * std::pow(1.0e5, halton(k, 3));  // 1e-6 .. 1e-1
    ++k;
    const double ps = if97ns::psat(T);
    push(liquid ? ps * (1.0 + dec) : ps * (1.0 - dec), T, "sat");
  }
  have = out.size();
  k = 1 + offset;
  const double Tedges[] = {d.T_lo * (1 + 1e-9), d.T_hi * (1 - 1e-9), if97ns::T_13 * (1 - 1e-6),
                           if97ns::T_13 * (1 + 1e-6), if97ns::T_25 * (1 - 1e-6),
                           if97ns::T_25 * (1 + 1e-6)};
  while (out.size() < have + n_edge && k < offset + 400 * n_edge + 100) {
    const unsigned long m = k++;
    const double u = halton(m, 3);
    const unsigned which = static_cast<unsigned>(m % 8);
    double T = d.T_lo + halton(m, 2) * (d.T_hi - d.T_lo);
    double lo, hi;
    double p;
    if (which < 6) {
      T = Tedges[which];
      p_range(T, lo, hi);
      if (!(hi > lo)) continue;
      p = liquid ? lo + u * (hi - lo) : std::exp(std::log(lo) + u * (std::log(hi) - std::log(lo)));
    } else if (which == 6) {
      p_range(T, lo, hi);
      p = hi * (1 - 1e-9);  // p limit
    } else {
      // B23 +-1e-3 relative
      T = 623.15 + halton(m, 2) * (863.15 - 623.15);
      p = if97ns::p_b23(T) * (1.0 + (u < 0.5 ? -1e-3 : 1e-3));
    }
    push(p, T, "edge");
  }
  have = out.size();
  k = 1 + offset;
  if (!d.bands.empty() && n_band > 0) {
    while (out.size() < have + n_band && k < offset + 400 * n_band + 100) {
      const unsigned long m = k++;
      const auto& b = d.bands[m % d.bands.size()];
      const double lo = std::max(b[0], d.T_lo), hi = std::min(b[1], d.T_hi);
      if (!(hi > lo)) continue;
      const double T = lo + halton(m, 2) * (hi - lo);
      double plo, phi;
      p_range(T, plo, phi);
      if (!(phi > plo)) continue;
      const double u = halton(m, 3);
      push(liquid ? plo + u * (phi - plo) : std::exp(std::log(plo) + u * (std::log(phi) - std::log(plo))), T, "band");
    }
  }
  return out;
}

/// Scale of the jet entries at a truth point: the entry (i,j) of the jet is scaled by
/// rho^i E0^j / cv with E0 = cv T, so that s_e*E0/cv = 1 and all entries are O(1).
struct Scales {
  double rho = 1.0, E0 = 1.0, cv = 1.0;
  [[nodiscard]] double entry(int i, int j) const {
    return std::pow(rho, i) * std::pow(E0, j) / cv;
  }
};
[[nodiscard]] inline Scales scales_of(const EosPoint& truth) {
  Scales s;
  s.rho = truth.rho;
  s.cv = 1.0 / truth.T_e;
  s.E0 = s.cv * truth.T;
  return s;
}

/// Max-norm of the order-m jet entries (scaled).
[[nodiscard]] inline double jet_norm(const SJet& j, int m, const Scales& sc) {
  double r = 0.0;
  for (int i = 0; i <= m; ++i) r = std::max(r, std::abs(j(i, m - i)) * sc.entry(i, m - i));
  return r;
}
[[nodiscard]] inline double jet_diff_norm(const SJet& a, const SJet& b, int m, const Scales& sc) {
  double r = 0.0;
  for (int i = 0; i <= m; ++i) r = std::max(r, std::abs(a(i, m - i) - b(i, m - i)) * sc.entry(i, m - i));
  return r;
}

/// Surrogate cp from the first-order outputs: cp = cv + T p_T^2 / (rho^2 (dp/drho)_T).
[[nodiscard]] inline double cp_of(const EosPoint& o) {
  const double A = o.p_rho - o.p_e * o.T_rho / o.T_e;
  return 1.0 / o.T_e + o.T * o.p_e * o.p_e / (o.T_e * o.T_e * o.rho * o.rho * A);
}

}  // namespace stdg::eos::verify

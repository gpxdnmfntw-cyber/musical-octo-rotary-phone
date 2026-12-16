#pragma once
// Checks (1) accuracy, (2a) consistency identities, (4) smoothness, (5) status flags of the
// EOS-surrogate verification suite. Every limit is derived (D16): from the surrogate's own claim
// (ClaimedErrors), from the IF97 reference measured with the identical protocol, from a
// round-off bound, or from a finite-difference error estimate; none is hand-picked per test.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <functional>
#include <random>
#include <string>
#include <vector>

#include "report.hpp"
#include "sampling.hpp"

namespace stdg::eos::verify {

struct Stat {
  double max = 0.0, sum2 = 0.0;
  std::size_t n = 0;
  std::vector<double> v;
  void add(double x) {
    if (!std::isfinite(x)) x = std::numeric_limits<double>::infinity();
    max = std::max(max, x);
    sum2 += std::isfinite(x) ? x * x : 0.0;
    ++n;
    v.push_back(x);
  }
  [[nodiscard]] double rms() const { return n ? std::sqrt(sum2 / static_cast<double>(n)) : 0.0; }
  [[nodiscard]] double quantile(double q) const {
    if (v.empty()) return 0.0;
    auto w = v;
    std::sort(w.begin(), w.end());
    return w[static_cast<std::size_t>(q * static_cast<double>(w.size() - 1))];
  }
};

struct SuiteOptions {
  std::size_t n_bulk = 3000, n_sat = 600, n_edge = 600, n_band = 600;
  std::size_t n_fd = 150;       ///< states for finite-difference derivative checks
  std::size_t n_rays = 60;      ///< rays for the status/extension checks
  std::size_t n_far = 200;      ///< far-field states
  std::string tag;
};

// ------------------------------------------------------------------------------------------
// (1) accuracy against IF97 on independent samples
template <EosSurrogate S>
void check_accuracy(const S& sur, const std::vector<Sample>& samples, Report& rep) {
  const ClaimedErrors cl = sur.claimed();
  const char* names[] = {"s", "T", "p", "c2", "cv", "g", "cp", "second", "third"};
  const std::size_t nq = 9;
  std::vector<std::vector<Stat>> st(4, std::vector<Stat>(nq));  // by category (bulk, sat, edge, band)
  std::size_t not_in_table = 0, total = 0;
  double worst_g_ratio = 0.0;
  std::size_t n_layer = 0;
  double layer_s = 0.0;
  for (const auto& s : samples) {
    const EosPoint& t = s.truth.pt;
    const EosPoint o = sur.evaluate(t.rho, t.e);
    ++total;
    if constexpr (requires { sur.routing_ambiguous(t.T, o); }) {
      if (o.status == Status::in_table && sur.routing_ambiguous(t.T, o)) {
        ++n_layer;
        layer_s = std::max(layer_s, std::abs(o.s - t.s));
        continue;
      }
    }
    if (o.status != Status::in_table) {
      ++not_in_table;
      continue;
    }
    const std::size_t c = s.cat == "bulk" ? 0 : (s.cat == "sat" ? 1 : (s.cat == "edge" ? 2 : 3));
    const Scales sc = scales_of(t);
    const double cv_t = 1.0 / t.T_e;
    std::array<double, 9> e{};
    e[0] = std::abs(o.s - t.s);
    e[1] = std::abs(o.T - t.T);
    e[2] = std::abs(o.p - t.p) / (t.rho * t.c2);
    e[3] = std::abs(o.c2 - t.c2) / t.c2;
    e[4] = std::abs(1.0 / o.T_e - cv_t) / cv_t;
    // g at fixed (rho,e): delta g = delta p / rho - s delta T - T delta s (+ second order); the
    // limit is built from the claims for s, T, p (see below), so only the ratio is reported here.
    e[5] = std::abs(o.g - t.g);
    const double g_allow = cl.p_rel_rhoc2 * t.rho * t.c2 / t.rho + std::abs(t.s) * cl.T_abs +
                           t.T * cl.s_abs;
    worst_g_ratio = std::max(worst_g_ratio, e[5] / std::max(g_allow, 1e-300));
    e[6] = std::abs(cp_of(o) - s.truth.pt.rho * 0.0 - cp_of(t)) / cp_of(t);
    e[7] = jet_diff_norm(o.sj, t.sj, 2, sc) / jet_norm(t.sj, 2, sc);
    e[8] = cl.jet_order >= 3 ? jet_diff_norm(o.sj, t.sj, 3, sc) / jet_norm(t.sj, 3, sc) : 0.0;
    for (std::size_t q = 0; q < nq; ++q) st[c][q].add(e[q]);
  }
  if constexpr (requires { sur.routing_layer_s_limit; }) {
    if (n_layer > 0)
      rep.add("accuracy.routing_layer", "accuracy",
              "samples whose (rho,e) is solved by a neighbouring equation (region-routing layer) differ from the (p,T) truth by at most the documented IF97 inconsistency (release Table 43, s)",
              layer_s, sur.routing_layer_s_limit, std::to_string(n_layer) + " samples excluded from the statistics above");
  }
  Table tb;
  tb.name = "accuracy_by_category";
  tb.columns = {"category", "quantity_index", "n", "max", "rms", "p99"};
  Table names_t;
  const char* cats[] = {"bulk", "sat", "edge", "band"};
  double overall[9] = {};
  for (std::size_t c = 0; c < 4; ++c)
    for (std::size_t q = 0; q < nq; ++q) {
      tb.rows.push_back({static_cast<double>(c), static_cast<double>(q), static_cast<double>(st[c][q].n),
                         st[c][q].max, st[c][q].rms(), st[c][q].quantile(0.99)});
      overall[q] = std::max(overall[q], st[c][q].max);
    }
  rep.tables.push_back(tb);
  std::string qn, cn;
  for (auto* n : names) qn += std::string(n) + ",";
  for (auto* n : cats) cn += std::string(n) + ",";
  rep.notes.emplace_back("accuracy_quantities", qn);
  rep.notes.emplace_back("accuracy_categories", cn);
  if (st[3][0].n > 0) {
    const double claims[] = {cl.s_abs, cl.T_abs, cl.p_rel_rhoc2, cl.c2_rel, cl.cv_rel};
    double ratio = 0.0;
    for (std::size_t q = 0; q < 5; ++q) ratio = std::max(ratio, st[3][q].max / claims[q]);
    if (cl.jet_order >= 3) ratio = std::max(ratio, st[3][8].max / cl.third_rel);
    rep.add("accuracy.band", "accuracy",
            "worst ratio (measured max / claimed) of s, T, p, c2, cv, third over samples in the declared transition bands (Domain::bands, e.g. liquid region 1 -> 3); limit 1",
            ratio, 1.0, std::to_string(st[3][0].n) + " in-band states");
  }
  const double frac = total ? static_cast<double>(not_in_table) / static_cast<double>(total) : 1.0;
  rep.add("status.coverage", "status",
          "fraction of independent domain samples (stable states of the declared Domain) not returned in_table; limit 0",
          frac, 0.0, std::to_string(not_in_table) + " of " + std::to_string(total));
  rep.add("accuracy.s", "accuracy", "max |ds| [J/(kg K)] vs IF97 over in_table samples; limit = claimed s_abs",
          overall[0], cl.s_abs);
  rep.add("accuracy.T", "accuracy", "max |dT| [K]; limit = claimed T_abs", overall[1], cl.T_abs);
  rep.add("accuracy.p", "accuracy", "max |dp|/(rho c^2); limit = claimed p_rel_rhoc2", overall[2], cl.p_rel_rhoc2);
  rep.add("accuracy.c2", "accuracy", "max |dc^2|/c^2; limit = claimed c2_rel", overall[3], cl.c2_rel);
  rep.add("accuracy.cv", "accuracy", "max |dc_v|/c_v (c_v = 1/T_e); limit = claimed cv_rel", overall[4], cl.cv_rel);
  rep.add("accuracy.g", "accuracy",
          "max |dg|/allowed with allowed = claimed (dp/rho + s dT + T ds) at fixed (rho,e); limit 1", worst_g_ratio, 1.0);
  rep.add("accuracy.cp", "accuracy", "max |dc_p|/c_p (derived from T_e,p_e,p_rho,T_rho); limit = max(cv_rel, c2_rel) x 4 (c_p amplifies c_v and kappa_T errors)",
          overall[6], 4.0 * std::max(cl.cv_rel, cl.c2_rel));
  rep.add("accuracy.second", "accuracy", "scaled 2nd-derivative tensor of s relative error; limit = max(cv_rel, c2_rel) x 4",
          overall[7], 4.0 * std::max(cl.cv_rel, cl.c2_rel));
  if (cl.jet_order >= 3)
    rep.add("accuracy.third", "accuracy", "scaled 3rd-derivative tensor of s relative error; limit = claimed third_rel",
            overall[8], cl.third_rel);
}

// ------------------------------------------------------------------------------------------
// (2a) algebraic thermodynamic identities on the surrogate's own outputs
template <EosSurrogate S>
void check_identities(const S& sur, const std::vector<Sample>& samples, Report& rep) {
  const ClaimedErrors cl = sur.claimed();
  const double tol = std::max(64.0 * eps, cl.consistency_rel);
  const char* ids[] = {"T_s_e", "p_from_s", "T_rho_T_e", "p_rho_p_e", "maxwell", "g", "g_jac", "c2_routes"};
  double worst[8] = {};
  std::size_t n = 0;
  auto rel = [](double lhs, double rhs, double scale) {
    return std::abs(lhs - rhs) / std::max(scale, 1e-300);
  };
  for (const auto& smp : samples) {
    const EosPoint o = sur.evaluate(smp.truth.pt.rho, smp.truth.pt.e);
    if (o.status != Status::in_table) continue;
    ++n;
    const double r = o.rho, T = o.T;
    const double se = o.sj(0, 1), sr = o.sj(1, 0), sre = o.sj(1, 1), see = o.sj(0, 2),
                 srr = o.sj(2, 0);
    worst[0] = std::max(worst[0], rel(T * se, 1.0, 1.0));
    worst[1] = std::max(worst[1], rel(o.p, -r * r * sr / se, std::abs(o.p) + std::abs(r * r * sr / se)));
    const double Tr = -sre / (se * se), Te = -see / (se * se);
    worst[2] = std::max({worst[2], rel(o.T_rho, Tr, std::abs(o.T_rho) + std::abs(Tr)),
                         rel(o.T_e, Te, std::abs(o.T_e) + std::abs(Te))});
    const double pr = -2.0 * r * sr / se - r * r * srr / se + r * r * sr * sre / (se * se);
    const double pe = -r * r * sre / se + r * r * sr * see / (se * se);
    const double pr_sc = std::abs(2.0 * r * sr / se) + std::abs(r * r * srr / se) + std::abs(r * r * sr * sre / (se * se));
    const double pe_sc = std::abs(r * r * sre / se) + std::abs(r * r * sr * see / (se * se));
    worst[3] = std::max({worst[3], rel(o.p_rho, pr, pr_sc), rel(o.p_e, pe, pe_sc)});
    // Maxwell relation d_e(s_rho) = d_rho(s_e):  rho^2 T_rho = T p_e - p T_e
    worst[4] = std::max(worst[4], rel(r * r * o.T_rho, T * o.p_e - o.p * o.T_e,
                                      std::abs(r * r * o.T_rho) + std::abs(T * o.p_e) + std::abs(o.p * o.T_e)));
    worst[5] = std::max(worst[5], rel(o.g, o.e + o.p / r - T * o.s,
                                      std::abs(o.g) + std::abs(o.e) + std::abs(o.p / r) + std::abs(T * o.s)));
    const double gr = o.p_rho / r - o.s * o.T_rho, ge = o.p_e / r - o.s * o.T_e;
    worst[6] = std::max({worst[6], rel(o.g_rho, gr, std::abs(o.p_rho / r) + std::abs(o.s * o.T_rho)),
                         rel(o.g_e, ge, std::abs(o.p_e / r) + std::abs(o.s * o.T_e))});
    // c^2 by three routes: reported, (dp/drho)_T + T p_e^2/(rho^2 T_e)..., P3.2 from the s-jet
    const double A = o.p_rho - o.p_e * o.T_rho / o.T_e;
    const double c2b = A + T * o.p_e * o.p_e / (o.T_e * r * r);
    const double c2a = o.p_rho + o.p * o.p_e / (r * r);
    const double c2c = 2.0 * o.p / r - r * r / (se * se * se) * (se * se * srr - 2.0 * se * sr * sre + sr * sr * see);
    const double sc = std::abs(o.p_rho) + std::abs(o.p * o.p_e / (r * r)) + std::abs(o.p_e * o.T_rho / o.T_e) +
                      std::abs(T * o.p_e * o.p_e / (o.T_e * r * r)) + std::abs(o.c2);
    worst[7] = std::max({worst[7], rel(o.c2, c2a, sc), rel(o.c2, c2b, sc), rel(o.c2, c2c, sc + std::abs(c2c))});
  }
  std::string nm;
  for (int i = 0; i < 8; ++i) {
    rep.add(std::string("consistency.") + ids[i], "consistency",
            "max relative defect of the identity on in_table samples (relative to the sum of the magnitudes of its terms); limit = max(64 eps, claimed consistency_rel)",
            worst[i], tol, std::to_string(n) + " states");
  }
}

// ------------------------------------------------------------------------------------------
// (2b) derivatives are derivatives: finite differences with a derived error estimate
namespace detail {

/// 4th-order central difference at steps h and 2h; the error of D4(h) is estimated by Richardson
/// extrapolation, err ~ (D4(2h) - D4(h)) / 15 (error ~ h^4); the tolerance used is 5x that
/// estimate (covers the next error term for the step sizes used) plus the evaluation noise
/// 16 max(eps, noise_rel) max|v| / h of the difference quotient; noise_rel is the surrogate's declared
/// evaluation round-off level (ClaimedErrors::consistency_rel; cancellation in the jets exceeds eps).
struct FD {
  double d4 = 0.0, tol = 0.0;
};
inline FD fd_central(const std::array<double, 9>& v, double h, double noise_rel) {  // v[k] = value at offset (k-4) h
  FD r;
  const double d_h = (8.0 * (v[5] - v[3]) - (v[6] - v[2])) / (12.0 * h);
  const double d_2h = (8.0 * (v[6] - v[2]) - (v[8] - v[0])) / (24.0 * h);
  double m = 0.0;
  for (double x : v) m = std::max(m, std::abs(x));
  r.d4 = d_h;
  r.tol = 5.0 * std::abs(d_2h - d_h) / 15.0 + 16.0 * std::max(eps, noise_rel) * m / h;
  return r;
}
inline double fd_ratio(double exact, const FD& f) { return std::abs(exact - f.d4) / std::max(f.tol, 1e-300); }

}  // namespace detail

template <EosSurrogate S>
void check_derivatives(const S& sur, const std::vector<Sample>& samples, std::size_t n_fd, Report& rep) {
  const ClaimedErrors cl = sur.claimed();
  double worst_first = 0.0, worst_jet = 0.0, worst_c2 = 0.0;
  std::size_t used = 0, skipped = 0;
  const std::size_t stride = std::max<std::size_t>(1, samples.size() / std::max<std::size_t>(n_fd, 1));
  const double hh = 1e-3;  // step in (ln rho, e/E0)
  for (std::size_t k = 0; k < samples.size() && used < n_fd; k += stride) {
    const EosPoint& t = samples[k].truth.pt;
    const Scales sc = scales_of(t);
    auto at = [&](int ia, int ib) { return sur.evaluate(t.rho * std::exp(hh * ia), t.e + sc.E0 * hh * ib); };
    std::array<EosPoint, 9> ra, rb;  // along ln rho (a) and e (b): offsets -4..4
    bool ok = true;
    for (int i = -4; i <= 4; ++i) {
      const auto u = static_cast<std::size_t>(i + 4);
      ra[u] = at(i, 0);
      rb[u] = at(0, i);
      if (ra[u].status != Status::in_table || rb[u].status != Status::in_table) ok = false;
    }
    if constexpr (requires { sur.region_of(t.rho, t.e); }) {
      // the stencil must lie in one equation of the surrogate (equations differ by their documented
      // inconsistency; the jump across their boundary is what smoothness.* measures)
      const int reg = sur.region_of(t.rho, t.e);
      for (int i = -4; i <= 4 && ok; ++i)
        ok = sur.region_of(t.rho * std::exp(hh * i), t.e) == reg &&
             sur.region_of(t.rho, t.e + sc.E0 * hh * i) == reg;
    }
    if (!ok) {
      ++skipped;
      continue;
    }
    ++used;
    const EosPoint& c = ra[4];
    auto fd_a = [&](auto get) {
      std::array<double, 9> v{};
      for (std::size_t i = 0; i < 9; ++i) v[i] = get(ra[i]);
      return detail::fd_central(v, hh, cl.consistency_rel);
    };
    auto fd_b = [&](auto get) {
      std::array<double, 9> v{};
      for (std::size_t i = 0; i < 9; ++i) v[i] = get(rb[i]);
      return detail::fd_central(v, hh, cl.consistency_rel);
    };
    struct Q {
      double (*get)(const EosPoint&);
      double d_rho, d_e;
    };
    const Q qs[] = {
        {[](const EosPoint& o) { return o.T; }, c.T_rho, c.T_e},
        {[](const EosPoint& o) { return o.p; }, c.p_rho, c.p_e},
        {[](const EosPoint& o) { return o.g; }, c.g_rho, c.g_e},
    };
    for (const auto& q : qs) {
      worst_first = std::max(worst_first, detail::fd_ratio(c.rho * q.d_rho, fd_a(q.get)));
      worst_first = std::max(worst_first, detail::fd_ratio(sc.E0 * q.d_e, fd_b(q.get)));
    }
    for (int m = 0; m < std::min(cl.jet_order, 3); ++m)
      for (int i = 0; i <= m; ++i) {
        const int j = m - i;
        auto getm = [i, j](const EosPoint& o) { return o.sj(i, j); };
        worst_jet = std::max(worst_jet, detail::fd_ratio(c.rho * c.sj(i + 1, j), fd_a(getm)));
        worst_jet = std::max(worst_jet, detail::fd_ratio(sc.E0 * c.sj(i, j + 1), fd_b(getm)));
      }
    // c^2 against the isentropic derivative of p: integrate de/drho = p/rho^2 with RK4 (step
    // halving: the stencil is evaluated with `sub` and 2 `sub` RK4 steps per h and the difference
    // is added to the tolerance)
    bool stencil_ok = true;
    auto isentrope = [&](double rho_end, int sub) {
      double rho = t.rho, e = t.e;
      const double dr = (rho_end - t.rho) / sub;
      auto f = [&](double r, double ee) { return sur.evaluate(r, ee).p / (r * r); };
      for (int s = 0; s < sub; ++s) {
        const double k1 = f(rho, e), k2 = f(rho + dr / 2, e + dr / 2 * k1), k3 = f(rho + dr / 2, e + dr / 2 * k2),
                     k4 = f(rho + dr, e + dr * k3);
        e += dr / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4);
        rho += dr;
      }
      const EosPoint end = sur.evaluate(rho, e);
      if (end.status != Status::in_table) stencil_ok = false;
      if constexpr (requires { sur.region_of(rho, e); }) {
        if (sur.region_of(rho, e) != sur.region_of(t.rho, t.e)) stencil_ok = false;
      }
      return end.p;
    };
    const double hr = t.rho * 1e-3;
    auto stencil = [&](int sub) {
      std::array<double, 9> v{};
      for (int i = -4; i <= 4; ++i)
        v[static_cast<std::size_t>(i + 4)] = i == 0 ? t.p : isentrope(t.rho + i * hr, sub * std::abs(i));
      return detail::fd_central(v, hr, cl.consistency_rel);
    };
    const auto a1 = stencil(1), a2 = stencil(2);
    detail::FD fdc = a2;
    fdc.tol += std::abs(a1.d4 - a2.d4);
    if (stencil_ok) worst_c2 = std::max(worst_c2, detail::fd_ratio(c.c2, fdc));
    else ++skipped;
  }
  const std::string note = std::to_string(used) + " states used, " + std::to_string(skipped) +
                           " skipped (stencil leaves the table)";
  rep.add("consistency.fd_first", "consistency",
          "T,p,g first derivatives vs 4th-order central differences; ratio |exact-D4| / (5 |D4(2h)-D4(h)|/15 + 16 eps max|v|/h) <= 1",
          worst_first, 1.0, note);
  rep.add("consistency.fd_jet", "consistency",
          "jet entries of order m+1 are the derivatives of the order-m entries (exact coefficient derivatives); same ratio",
          worst_jet, 1.0, note);
  rep.add("consistency.fd_c2", "consistency",
          "c^2 vs isentropic dp/drho (RK4 integration of de = p/rho^2 drho on the surrogate, same ratio, RK4 step-halving difference added to the tolerance)",
          worst_c2, 1.0, note);
}

// ------------------------------------------------------------------------------------------
// (4) continuity of value and derivatives across interfaces

struct JumpQuantities {
  double s = 0, T = 0, p = 0, c2 = 0, cv = 0;
  std::array<double, 4> jet{};  ///< scaled max-norm jump of the order-m jet entries, m = 0..3
};

/// Jump of the jet across an interface along its level-set normal: one-sided quadratic
/// extrapolation to the interface from steps delta, 2 delta, 3 delta (in (ln rho, e/E0)) on each side.
/// The extrapolation error of a function with continuous derivatives up to order 2 is O(delta^3 [Q''']) and the
/// even-order parts cancel in the difference of the two sides.
template <EosSurrogate S>
[[nodiscard]] inline bool interface_jump(const S& sur, const InterfacePoint& ip, double delta,
                                         JumpQuantities& jq) {
  const EosPoint c = sur.evaluate(ip.rho, ip.e);
  if (c.status == Status::invalid) return false;
  const Scales sc = scales_of(c);
  double na = ip.rho * ip.phi_rho, nb = sc.E0 * ip.phi_e;
  const double nn = std::hypot(na, nb);
  if (!(nn > 0.0)) return false;
  na /= nn;
  nb /= nn;
  auto side = [&](double sgn, EosPoint& e0, std::array<double, 4>* jets, bool& ok) {
    EosPoint p1 = sur.evaluate(ip.rho * std::exp(sgn * delta * na), ip.e + sc.E0 * sgn * delta * nb);
    EosPoint p2 = sur.evaluate(ip.rho * std::exp(sgn * 2 * delta * na), ip.e + sc.E0 * sgn * 2 * delta * nb);
    EosPoint p3 = sur.evaluate(ip.rho * std::exp(sgn * 3 * delta * na), ip.e + sc.E0 * sgn * 3 * delta * nb);
    if (p1.status == Status::invalid || p2.status == Status::invalid || p3.status == Status::invalid) ok = false;
    auto ex = [](double v1, double v2, double v3) { return 3.0 * v1 - 3.0 * v2 + v3; };  // quadratic extrapolation to 0
    e0.s = ex(p1.s, p2.s, p3.s);
    e0.T = ex(p1.T, p2.T, p3.T);
    e0.p = ex(p1.p, p2.p, p3.p);
    e0.c2 = ex(p1.c2, p2.c2, p3.c2);
    e0.T_e = ex(p1.T_e, p2.T_e, p3.T_e);
    for (int i = 0; i <= 3; ++i)
      for (int j = 0; i + j <= 3; ++j) e0.sj(i, j) = ex(p1.sj(i, j), p2.sj(i, j), p3.sj(i, j));
    (void)jets;
  };
  EosPoint a, b;
  bool ok = true;
  side(+1.0, a, nullptr, ok);
  side(-1.0, b, nullptr, ok);
  if (!ok) return false;
  jq.s = std::abs(a.s - b.s);
  jq.T = std::abs(a.T - b.T);
  jq.p = std::abs(a.p - b.p) / (c.rho * c.c2);
  jq.c2 = std::abs(a.c2 - b.c2) / c.c2;
  jq.cv = std::abs(1.0 / a.T_e - 1.0 / b.T_e) * c.T_e;
  for (int m = 0; m <= 3; ++m) jq.jet[static_cast<std::size_t>(m)] = jet_diff_norm(a.sj, b.sj, m, sc) / std::max(jet_norm(c.sj, m, sc), 1e-300);
  return true;
}

/// Jump with the step ladder delta = 1e-4, 1e-5, 1e-6 (in (ln rho, e/E0)), elementwise minimum. A true
/// jump J0 is independent of delta; the extrapolation error of the one-sided quadratic fit grows like
/// delta^4 times the 4th-derivative jump (a C^3 blend with a thin zone leaks that term into the value jump),
/// so the smallest step shows the converged jump, while evaluation noise stays far below every claim.
template <EosSurrogate S>
[[nodiscard]] inline bool interface_jump_min(const S& sur, const InterfacePoint& ip, JumpQuantities& out) {
  bool any = false;
  for (double d : {1e-4, 1e-5, 1e-6}) {
    JumpQuantities j;
    if (!interface_jump(sur, ip, d, j)) continue;
    if (!any) {
      out = j;
      any = true;
    } else {
      out.s = std::min(out.s, j.s);
      out.T = std::min(out.T, j.T);
      out.p = std::min(out.p, j.p);
      out.c2 = std::min(out.c2, j.c2);
      out.cv = std::min(out.cv, j.cv);
      for (std::size_t m = 0; m < 4; ++m) out.jet[m] = std::min(out.jet[m], j.jet[m]);
    }
  }
  return any;
}

template <EosSurrogate S>
void check_interfaces(const S& sur, Report& rep) {
  if constexpr (HasInterfaces<S>) {
    const ClaimedErrors cl = sur.claimed();
    const auto pts = sur.interfaces();
    const If97Reference truth(sur.domain().phase);
    constexpr std::size_t nk = 4;
    // worst ratio jump / limit by kind (0..3) and quantity (s, T, p, c2, cv, third); index nk = all kinds
    std::array<std::array<double, 6>, nk + 1> wr{};
    std::array<std::size_t, nk + 1> cnt{};
    std::array<std::array<double, 4>, nk + 1> order_jump{};
    Table tb;
    tb.name = "interface_jumps";
    tb.columns = {"index", "kind", "rho", "e", "jump_s", "jump_T", "jump_p_rel", "jump_c2_rel", "jump_cv_rel",
                  "jet0", "jet1", "jet2", "jet3", "truth_jump_s", "truth_jump_T", "truth_jump_p_rel",
                  "truth_jump_c2_rel", "truth_jump_cv_rel", "truth_jet3"};
    for (std::size_t k = 0; k < pts.size(); ++k) {
      JumpQuantities jq, jt;
      if (!interface_jump_min(sur, pts[k], jq)) continue;
      if (!interface_jump_min(truth, pts[k], jt)) continue;
      // limits: same-protocol IF97 jump + 2 x claimed (each side may be off by its claim)
      const double lim[6] = {jt.s + 2.0 * cl.s_abs, jt.T + 2.0 * cl.T_abs, jt.p + 2.0 * cl.p_rel_rhoc2,
                             jt.c2 + 2.0 * cl.c2_rel, jt.cv + 2.0 * cl.cv_rel, jt.jet[3] + 2.0 * cl.third_rel};
      const double val[6] = {jq.s, jq.T, jq.p, jq.c2, jq.cv, jq.jet[3]};
      const auto kind = static_cast<std::size_t>(pts[k].kind);
      for (std::size_t g : {kind, nk}) {
        ++cnt[g];
        for (std::size_t q = 0; q < 6; ++q) wr[g][q] = std::max(wr[g][q], val[q] / lim[q]);
        for (std::size_t m = 0; m < 4; ++m) order_jump[g][m] = std::max(order_jump[g][m], jq.jet[m]);
      }
      tb.rows.push_back({static_cast<double>(k), static_cast<double>(kind), pts[k].rho, pts[k].e, jq.s, jq.T, jq.p, jq.c2,
                         jq.cv, jq.jet[0], jq.jet[1], jq.jet[2], jq.jet[3], jt.s, jt.T, jt.p, jt.c2, jt.cv, jt.jet[3]});
    }
    rep.tables.push_back(tb);
    const char* qn[6] = {"jump_s", "jump_T", "jump_p", "jump_c2", "jump_cv", "jump_third"};
    const char* qd[6] = {"value jump of s", "jump of T (first derivative of the potential)",
                         "jump of p/(rho c^2) (first derivative)", "jump of c^2 (second derivative)",
                         "jump of c_v (second derivative)", "jump of the scaled third-derivative tensor of s"};
    const std::string note_tail = ", steps 1e-4/1e-5/1e-6 in (ln rho, e/E0), minimum over the ladder; limit = same-protocol IF97 jump + 2 x claim";
    for (std::size_t q = 0; q < 6; ++q) {
      if (q == 5 && cl.jet_order < 3) continue;
      rep.add(std::string("smoothness.") + qn[q], "smoothness", std::string(qd[q]) + " across all patch/blend/equation interfaces, ratio to limit (<= 1: continuous within the claims)",
              wr[nk][q], 1.0, std::to_string(cnt[nk]) + " interface points" + note_tail);
      // per kind, only where present (blend_lateral: C^3 jumps at overlapping band-normal edges)
      for (std::size_t g = 0; g < nk; ++g)
        if (cnt[g] > 0)
          rep.add(std::string("smoothness.") + to_string(static_cast<InterfaceKind>(g)) + "." + qn[q], "smoothness",
                  std::string(qd[q]) + " on " + to_string(static_cast<InterfaceKind>(g)) + " interfaces, ratio to limit",
                  wr[g][q], 1.0, std::to_string(cnt[g]) + " interface points" + note_tail);
    }
    rep.add_flag("smoothness.interfaces_found", "smoothness", "at least one interface point was evaluated", cnt[nk] > 0,
                 static_cast<double>(cnt[nk]));
    for (std::size_t g = 0; g <= nk; ++g)
      for (int m = 0; m < 4; ++m)
        if (cnt[g] > 0)
          rep.notes.emplace_back(std::string("interface_jet_jump_") + (g == nk ? "all" : to_string(static_cast<InterfaceKind>(g))) +
                                     "_order" + std::to_string(m),
                                 std::to_string(order_jump[g][static_cast<std::size_t>(m)]));
  }
}

// ------------------------------------------------------------------------------------------
// transition bands: error profiles along isobars through every declared band (e.g. region 1 -> 3)
template <EosSurrogate S>
void check_band_profile(const S& sur, Report& rep) {
  const Domain dom = sur.domain();
  if (dom.bands.empty()) return;
  const ClaimedErrors cl = sur.claimed();
  Table tb;
  tb.name = "band_profile";
  tb.columns = {"T", "p", "ds", "dT", "dp_rel", "dc2_rel", "dcv_rel"};
  double worst = 0.0;
  std::size_t n = 0;
  for (const auto& b : dom.bands)
    for (double pf : {0.05, 0.4, 0.95})
      for (int i = 0; i <= 120; ++i) {
        const double T = std::max(b[0], dom.T_lo) + (std::min(b[1], dom.T_hi) - std::max(b[0], dom.T_lo)) * i / 120.0;
        const double ps = T < if97ns::Tc ? if97ns::psat(T) : 0.0;
        const double p = std::max(ps, dom.p_lo) + pf * (dom.p_hi - std::max(ps, dom.p_lo));
        const auto t = truth_pT(dom.phase, p, T);
        if (!t || !in_domain(dom, p, T, t->pt.rho)) continue;
        const EosPoint o = sur.evaluate(t->pt.rho, t->pt.e);
        if (o.status != Status::in_table) {
          worst = std::numeric_limits<double>::infinity();
          continue;
        }
        const EosPoint& q = t->pt;
        const double e[5] = {std::abs(o.s - q.s), std::abs(o.T - q.T), std::abs(o.p - q.p) / (q.rho * q.c2),
                             std::abs(o.c2 - q.c2) / q.c2, std::abs(1.0 / o.T_e - 1.0 / q.T_e) * q.T_e};
        const double c[5] = {cl.s_abs, cl.T_abs, cl.p_rel_rhoc2, cl.c2_rel, cl.cv_rel};
        for (int k = 0; k < 5; ++k) worst = std::max(worst, e[k] / c[k]);
        tb.rows.push_back({T, p, e[0], e[1], e[2], e[3], e[4]});
        ++n;
      }
  rep.tables.push_back(tb);
  rep.add("accuracy.band_profile", "accuracy",
          "isobar profiles through the declared transition bands (3 pressures x 121 temperatures): worst error / claimed over s, T, p, c2, cv; limit 1",
          worst, 1.0, std::to_string(n) + " states");
}

// ------------------------------------------------------------------------------------------
// (5) status flags
template <EosSurrogate S>
void check_status(const S& sur, const std::vector<Sample>& samples, const SuiteOptions& opt, Report& rep) {
  const ClaimedErrors cl = sur.claimed();
  const Domain dom = sur.domain();
  // (a) invalid inputs
  const double nan = std::numeric_limits<double>::quiet_NaN(), inf = std::numeric_limits<double>::infinity();
  const std::array<std::array<double, 2>, 11> bad = {{{nan, 1e6}, {1000, nan}, {inf, 1e6}, {1000, inf},
                                                      {1000, -inf}, {0.0, 1e6}, {-5.0, 1e6}, {1e-300, 1e6},
                                                      {1000, -1e30}, {1e30, 1e6}, {1000, 1e30}}};
  int bad_not_invalid = 0;
  for (const auto& b : bad) {
    const EosPoint o = sur.evaluate(b[0], b[1]);
    if (o.status != Status::invalid) ++bad_not_invalid;
  }
  rep.add("status.invalid_inputs", "status", "non-finite, non-positive or absurd (rho,e) must return invalid; count of violations, limit 0",
          bad_not_invalid, 0.0);
  // (b) non-finite or non-physical output must carry invalid; in_table/extended must be finite
  std::mt19937_64 rng(12345);
  std::uniform_real_distribution<double> U(0.0, 1.0);
  std::size_t flagged_garbage = 0, tested = 0;
  // far field: states of the other phase and states outside the domain
  const std::string other = dom.phase == "liquid" ? "vapour" : "liquid";
  Domain od;
  od.phase = other;
  od.T_lo = 273.16;
  od.T_hi = 560.0;
  od.p_lo = 1000.0;
  od.p_hi = dom.phase == "liquid" ? 1.0e6 : 25e6;
  const auto far = make_samples(od, opt.n_far, 0, 0);
  std::size_t other_in_table = 0, other_n = 0, nonfinite_unflagged = 0;
  for (const auto& s : far) {
    ++other_n;
    const EosPoint o = sur.evaluate(s.truth.pt.rho, s.truth.pt.e);
    if (o.status == Status::in_table) {
      // the phase boundary is ambiguous only on the saturation line itself; the other phase's
      // stable states are at least 1e-3 relative in pressure away from it by construction
      ++other_in_table;
    }
    if (o.status != Status::invalid && !all_finite(o)) ++nonfinite_unflagged;
  }
  rep.add("status.other_phase", "status",
          "stable states of the other phase (T <= 560 K) must not be in_table; count of violations, limit 0",
          static_cast<double>(other_in_table), 0.0, std::to_string(other_n) + " states");
  // (c) random states in a wide box around the domain: finite unless invalid; T, c^2, c_v > 0 if in_table
  for (std::size_t k = 0; k < opt.n_far * 4; ++k) {
    const double rho = std::exp(std::log(1e-4) + U(rng) * (std::log(2500.0) - std::log(1e-4)));
    const double e = -3e5 + 8e6 * U(rng);
    const EosPoint o = sur.evaluate(rho, e);
    ++tested;
    if (o.status == Status::invalid) continue;
    if (!all_finite(o)) ++nonfinite_unflagged;
    else if (!(o.T > 0.0) || !(o.c2 > 0.0) || !(o.T_e > 0.0)) ++flagged_garbage;
  }
  rep.add("status.finite_or_invalid", "status",
          "every non-invalid result is finite; count of violations over far-field and wide-box random states, limit 0",
          static_cast<double>(nonfinite_unflagged), 0.0, std::to_string(tested + other_n) + " states");
  rep.add("status.physical_or_invalid", "status",
          "every non-invalid result has T > 0, c^2 > 0 and c_v > 0 (hyperbolic, thermodynamically sound); violations, limit 0",
          static_cast<double>(flagged_garbage), 0.0);
  // (d) rays out of the table
  std::size_t flicker = 0, reentries = 0, rays_done = 0, ext_found = 0, bad_ext_jump = 0;
  double worst_ext_ratio = 0.0;
  std::array<double, 4> ext_jump_order{};
  for (std::size_t k = 0; k < opt.n_rays && !samples.empty(); ++k) {
    const auto& smp = samples[(k * 7919) % samples.size()];
    const EosPoint& t = smp.truth.pt;
    const Scales sc = scales_of(t);
    if (sur.evaluate(t.rho, t.e).status != Status::in_table) continue;
    const double ang = 2.0 * 3.14159265358979323846 * halton(k + 1, 2);
    const double da = std::cos(ang), db = std::sin(ang);
    auto pos = [&](double r) { return std::array<double, 2>{t.rho * std::exp(r * da), t.e + sc.E0 * r * db}; };
    auto st = [&](double r) { const auto x = pos(r); return sur.evaluate(x[0], x[1]).status; };
    // march outward
    double r_in = 0.0, r_out = -1.0;
    for (double r = 1e-3; r <= 1.0; r *= 1.5) {
      if (st(r) != Status::in_table) {
        r_out = r;
        break;
      }
      r_in = r;
    }
    ++rays_done;
    if (r_out < 0.0) continue;
    // bisect the first transition
    for (int it = 0; it < 50; ++it) {
      const double m = 0.5 * (r_in + r_out);
      if (st(m) == Status::in_table) r_in = m;
      else r_out = m;
    }
    // sequence beyond: extended* then invalid*, never back to in_table (up to 1.0 in ray length)
    int phase = 0;  // 0 extended, 1 invalid
    bool fl = false;
    for (double r = r_out; r <= 1.0 + r_out; r += 0.01) {
      const Status s = st(r);
      if (s == Status::in_table) fl = true;
      if (s == Status::invalid) phase = 1;
      if (s == Status::extended && phase == 1) fl = true;
    }
    if (fl) ++(dom.convex ? flicker : reentries);
    // continuity in -> extended at the edge: jets of order <= extension_order, compared over the
    // bisection gap. A C^m function changes by at most 2 |D^{m+1}| x gap (two coordinates), plus
    // the evaluation round-off max(64 eps, consistency_rel) |D^m|.
    bool same_equation = true;
    if constexpr (requires { sur.region_of(t.rho, t.e); }) {
      // across an equation boundary the jump is the documented inconsistency (smoothness.* measures it)
      const auto xi = pos(r_in), xo = pos(r_out);
      same_equation = sur.region_of(xi[0], xi[1]) == sur.region_of(xo[0], xo[1]);
    }
    if (same_equation && st(r_out) == Status::extended) {
      ++ext_found;
      const auto xi = pos(r_in), xo = pos(r_out);
      const EosPoint pin = sur.evaluate(xi[0], xi[1]);
      const EosPoint pout = sur.evaluate(xo[0], xo[1]);
      const double dist = r_out - r_in;
      for (int m = 0; m <= std::min(cl.extension_order, 2); ++m) {
        const double nm = jet_norm(pin.sj, m, sc), nm1 = jet_norm(pin.sj, m + 1, sc);
        const double jmp = jet_diff_norm(pin.sj, pout.sj, m, sc);
        const double allowed = 2.0 * nm1 * dist + std::max(64.0 * eps, cl.consistency_rel) * nm;
        ext_jump_order[static_cast<std::size_t>(m)] = std::max(ext_jump_order[static_cast<std::size_t>(m)], jmp / std::max(nm, 1e-300));
        worst_ext_ratio = std::max(worst_ext_ratio, jmp / allowed);
        if (jmp > allowed) ++bad_ext_jump;
      }
    }
  }
  rep.add("status.no_flicker", "status",
          "along rays out of the table the status sequence is in_table*, extended*, invalid* (never back); violations, limit 0",
          static_cast<double>(flicker), 0.0,
          std::to_string(rays_done) + " rays" +
              (dom.convex ? std::string() : "; domain not convex in (ln rho, e): " + std::to_string(reentries) + " ray(s) re-enter the table (informational)"));
  rep.add("smoothness.extension_edge", "smoothness",
          "jet orders <= extension_order are continuous in_table->extended (bisected to the edge): violations of |jump| <= 2|D^(m+1)| gap + round-off, limit 0",
          static_cast<double>(bad_ext_jump), 0.0,
          std::to_string(ext_found) + " edge crossings; worst jet jumps by order " +
              std::to_string(ext_jump_order[0]) + "/" + std::to_string(ext_jump_order[1]) + "/" +
              std::to_string(ext_jump_order[2]) + "/" + std::to_string(ext_jump_order[3]));
}

}  // namespace stdg::eos::verify

#pragma once
// Checks (1) accuracy, (2a) consistency identities, (4) smoothness, (5) status flags of the
// EOS-surrogate verification suite. Accuracy limits are the declared T3 §7 targets (Targets) on
// single-equation zones and the ADR 0035 §2 band statement (BandTargets) in transition bands; the
// header claims are reported, not used as accuracy limits. Other limits come from the IF97
// reference measured with the identical protocol, from round-off, or from a finite-difference error
// estimate. The constants that are chosen rather than derived are listed, with their reasons, in
// docs/eos/surrogate-verification.md ("Declared constants").

#include <algorithm>
#include <array>
#include <concepts>
#include <limits>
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

/// g row of T3 §7 with the clamp of ADR 0035 §1: 1/2 Delta s_12(min(T, 623.15 K)) x 0.35 mK, with
/// Delta s_12 the entropy difference of IF97 regions 2 and 1 on the region-4 line.
[[nodiscard]] inline double g_target(double T, const Targets& tg = {}) {
  const double Tc = std::min(std::max(T, 273.16), tg.g_T_clamp);
  const double ps = if97ns::psat(Tc);
  const auto l = if97ns::evaluate_pT(if97ns::Equation::region1, ps, Tc);
  const auto v = if97ns::evaluate_pT(if97ns::Equation::region2, ps, Tc);
  if (!l || !v) return std::numeric_limits<double>::quiet_NaN();
  return 0.5 * (v.value().props.s - l.value().props.s) * tg.g_dTsat;
}

namespace detail {
/// value and first partials in (rho, e)
struct D2 {
  double v = 0, r = 0, e = 0;
};
inline D2 operator+(D2 a, D2 b) { return {a.v + b.v, a.r + b.r, a.e + b.e}; }
inline D2 operator-(D2 a, D2 b) { return {a.v - b.v, a.r - b.r, a.e - b.e}; }
inline D2 operator*(D2 a, D2 b) { return {a.v * b.v, a.r * b.v + a.v * b.r, a.e * b.v + a.v * b.e}; }
inline D2 operator*(double c, D2 a) { return {c * a.v, c * a.r, c * a.e}; }
inline D2 operator/(D2 a, D2 b) {
  const double q = a.v / b.v;
  return {q, (a.r - q * b.r) / b.v, (a.e - q * b.e) / b.v};
}
/// (d_rho c^2, d_e c^2) from the third-order jet of s(rho,e), with c^2 = 2p/rho - rho^2/s_e^3
/// (s_e^2 s_rr - 2 s_e s_r s_re + s_r^2 s_ee) and p = -rho^2 s_r/s_e (T3 P3.2).
inline std::array<double, 2> grad_c2(double rho, const SJet& j) {
  const D2 R{rho, 1, 0};
  const D2 sr{j(1, 0), j(2, 0), j(1, 1)}, se{j(0, 1), j(1, 1), j(0, 2)};
  const D2 srr{j(2, 0), j(3, 0), j(2, 1)}, sre{j(1, 1), j(2, 1), j(1, 2)}, see{j(0, 2), j(1, 2), j(0, 3)};
  const D2 p = -1.0 * (R * R * sr / se);
  const D2 c2 = 2.0 * (p / R) - (R * R / (se * se * se)) * (se * se * srr - 2.0 * (se * sr * sre) + sr * sr * see);
  return {c2.r, c2.e};
}
}  // namespace detail

/// Is a sample a transition-band state? The surrogate's indicator (ADR 0035 §3) when it has one,
/// otherwise the declared temperature box of Domain::bands (fallback for the IF97 reference and the
/// fixture, which have no blend).
template <EosSurrogate S>
[[nodiscard]] bool is_band_state(const S& sur, const Domain& dom, const EosPoint& truth) {
  if constexpr (HasBandIndicator<S>) {
    return static_cast<bool>(sur.in_transition_band(truth.rho, truth.e));
  } else {
    for (const auto& b : dom.bands)
      if (truth.T >= b[0] && truth.T <= b[1]) return true;
    return false;
  }
}

/// Temperature ranges in which ADR 0035 §2 splits the band figures (T3 R9.6 erratum).
inline constexpr std::array<double, 4> band_T_edges = {0.0, 623.15, 650.0, 1e300};
inline constexpr const char* band_T_names[3] = {"T<623.15K", "623.15K<=T<650K", "T>=650K"};

template <EosSurrogate S>
void check_accuracy(const S& sur, const std::vector<Sample>& samples, Report& rep, const Targets& tg = {},
                    const BandTargets& btg = {}) {
  const ClaimedErrors cl = sur.claimed();
  const Domain dom = sur.domain();
  // quantities: 0 s, 1 T, 2 p, 3 c2, 4 cv, 5 g (at fixed (p,T), ratio to the g row), 6 cp, 7 second, 8 third,
  // 9 grad_c2
  const char* names[] = {"s", "T", "p", "c2", "cv", "g_ratio", "cp", "second", "third", "grad_c2"};
  constexpr std::size_t nq = 10;
  // categories 0 bulk, 1 sat, 2 edge (single-equation zones, T3 §7 targets); 3 band (ADR 0035 §2)
  std::vector<std::vector<Stat>> st(4, std::vector<Stat>(nq));
  std::array<std::array<Stat, 3>, 3> band_by_T{};  // [T range][T, c2, cv]
  std::size_t band_unstable = 0;
  std::size_t not_in_table = 0, total = 0;
  std::size_t n_layer = 0;
  double layer_s = 0.0;
  for (const auto& s : samples) {
    const EosPoint& t = s.truth.pt;
    const EosPoint o = sur.evaluate(t.rho, t.e);
    ++total;
    // Region-routing layer of IF97 itself (two IF97 equations solve the same (rho,e)); available to
    // the IF97 reference only, never to a table surrogate (review of #122, N5).
    if constexpr (std::same_as<S, If97Reference>) {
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
    const bool band = is_band_state(sur, dom, t);
    const std::size_t c = band ? 3 : (s.cat == "sat" ? 1 : (s.cat == "edge" ? 2 : 0));
    const Scales sc = scales_of(t);
    const double cv_t = 1.0 / t.T_e;
    std::array<double, nq> e{};
    e[0] = std::abs(o.s - t.s);
    e[1] = std::abs(o.T - t.T);
    e[2] = std::abs(o.p - t.p) / (t.rho * t.c2);
    e[3] = std::abs(o.c2 - t.c2) / t.c2;
    e[4] = std::abs(1.0 / o.T_e - cv_t) / cv_t;
    // g at fixed (p,T) to first order: moving the surrogate state from its (p+dp, T+dT) back to (p,T)
    // changes g by -v dp + s dT, so dg|_(p,T) = dg|_(rho,e) - dp/rho + s dT (= -T ds for (A), P7.3)
    const double dg_pT = (o.g - t.g) - (o.p - t.p) / t.rho + t.s * (o.T - t.T);
    e[5] = std::abs(dg_pT) / g_target(t.T, tg);
    e[6] = std::abs(cp_of(o) - cp_of(t)) / cp_of(t);
    e[7] = jet_diff_norm(o.sj, t.sj, 2, sc) / jet_norm(t.sj, 2, sc);
    e[8] = cl.jet_order >= 3 ? jet_diff_norm(o.sj, t.sj, 3, sc) / jet_norm(t.sj, 3, sc) : 0.0;
    if (cl.jet_order >= 3) {
      const auto go = detail::grad_c2(o.rho, o.sj), gt = detail::grad_c2(t.rho, t.sj);
      e[9] = std::max(std::abs(t.rho * (go[0] - gt[0])), std::abs(cv_t * t.T * (go[1] - gt[1]))) / t.c2;
    }
    for (std::size_t q = 0; q < nq; ++q) st[c][q].add(e[q]);
    if (band) {
      std::size_t k = 0;
      while (k + 1 < 3 && t.T >= band_T_edges[k + 1]) ++k;
      band_by_T[k][0].add(e[1]);
      band_by_T[k][1].add(e[3]);
      band_by_T[k][2].add(e[4]);
      if (!(o.c2 > 0.0) || !(o.T_e > 0.0)) ++band_unstable;
    }
  }
  if constexpr (std::same_as<S, If97Reference>) {
    if (n_layer > 0)
      rep.add("accuracy.routing_layer", "accuracy",
              "IF97 reference only: samples whose (rho,e) is solved by a neighbouring equation (region-routing layer) differ from the (p,T) truth by at most the documented IF97 inconsistency (release Table 43, s)",
              layer_s, If97Reference::routing_layer_s_limit, std::to_string(n_layer) + " samples excluded from the statistics above");
  }
  Table tb;
  tb.name = "accuracy_by_category";
  tb.columns = {"category", "quantity_index", "n", "max", "rms", "p99"};
  const char* cats[] = {"bulk", "sat", "edge", "band"};
  std::array<double, nq> overall{};  // single-equation zones only (categories 0-2): ADR 0035 §2
  for (std::size_t c = 0; c < 4; ++c)
    for (std::size_t q = 0; q < nq; ++q) {
      tb.rows.push_back({static_cast<double>(c), static_cast<double>(q), static_cast<double>(st[c][q].n),
                         st[c][q].max, st[c][q].rms(), st[c][q].quantile(0.99)});
      if (c < 3) overall[q] = std::max(overall[q], st[c][q].max);
    }
  rep.tables.push_back(tb);
  std::string qn, cn;
  for (auto* n : names) qn += std::string(n) + ",";
  for (auto* n : cats) cn += std::string(n) + ",";
  rep.notes.emplace_back("accuracy_quantities", qn);
  rep.notes.emplace_back("accuracy_categories", cn);
  const std::size_t n_single = st[0][0].n + st[1][0].n + st[2][0].n;
  const std::string sz = std::to_string(n_single) + " in_table states in single-equation zones (band states excluded, ADR 0035 §2)";
  const double frac = total ? static_cast<double>(not_in_table) / static_cast<double>(total) : 1.0;
  rep.add("status.coverage", "status",
          "fraction of independent domain samples (stable states of the declared Domain) not returned in_table; limit 0",
          frac, 0.0, std::to_string(not_in_table) + " of " + std::to_string(total));
  // ---- gated: the T3 §7 targets on single-equation zones
  rep.add("accuracy.T", "accuracy", "max |dT| [K] vs IF97; limit = T3 §7 target 1 mK", overall[1], tg.T_abs, sz);
  rep.add("accuracy.p", "accuracy", "max |dp|/(rho c^2); limit = T3 §7 target 1e-6", overall[2], tg.p_rel_rhoc2, sz);
  rep.add("accuracy.c2", "accuracy", "max |dc^2|/c^2; limit = T3 §7 target 1e-4", overall[3], tg.c2_rel, sz);
  rep.add("accuracy.cv", "accuracy", "max |dc_v|/c_v (c_v = 1/T_e); limit = T3 §7 target 1e-4", overall[4], tg.cv_rel, sz);
  rep.add("accuracy.g", "accuracy",
          "max |dg| at fixed (p,T) (first order: dg|_(rho,e) - dp/rho + s dT) over the g row 1/2 Delta s_12(min(T, 623.15 K)) x 0.35 mK (T3 §7, ADR 0035 §1); limit 1",
          overall[5], 1.0, sz);
  if (cl.jet_order >= 3)
    rep.add("accuracy.grad_c2", "accuracy",
            "max(|d(rho d_rho c^2)|, |d(c_v T d_e c^2)|)/c^2 (third derivatives, P9.3); limit = T3 §7 target 5e-2",
            overall[9], tg.grad_c2_rel, sz);
  // ---- reported: quantities without a T3 §7 row (D16: no chosen limit)
  rep.report("accuracy.s", "accuracy", "max |ds| [J/(kg K)] (no T3 row; bounded through the g row, P7.3)", overall[0], sz);
  rep.report("accuracy.cp", "accuracy", "max |dc_p|/c_p (no T3 row; follows from the c_v, c^2 and p rows)", overall[6], sz);
  rep.report("accuracy.second", "accuracy", "scaled 2nd-derivative tensor of s, relative (no T3 row)", overall[7], sz);
  if (cl.jet_order >= 3)
    rep.report("accuracy.third", "accuracy", "scaled 3rd-derivative tensor of s, relative (T3 gates grad c^2 instead)", overall[8], sz);
  // ---- reported: the header claims against the measured maxima (never a limit)
  {
    const double claimed[] = {cl.s_abs, cl.T_abs, cl.p_rel_rhoc2, cl.c2_rel, cl.cv_rel, cl.third_rel};
    const double meas[] = {overall[0], overall[1], overall[2], overall[3], overall[4], overall[8]};
    const char* cid[] = {"s", "T", "p", "c2", "cv", "third"};
    for (std::size_t q = 0; q < 6; ++q) {
      if (q == 5 && cl.jet_order < 3) continue;
      rep.report(std::string("claim.") + cid[q], "claim",
                 std::string("measured max / header claim for ") + cid[q] + " (reported; > 1 means the header understates the error)",
                 claimed[q] > 0.0 ? meas[q] / claimed[q] : std::numeric_limits<double>::infinity(),
                 "claim " + std::to_string(claimed[q]) + " from: " + cl.source);
    }
  }
  // ---- transition bands (ADR 0035 §2): separate statistics against the band statement
  if (st[3][0].n > 0) {
    const double ratio = std::max({st[3][1].max / btg.T_abs, st[3][3].max / btg.c2_rel, st[3][4].max / btg.cv_rel});
    rep.add("accuracy.band", "accuracy",
            "transition-band states (indicator of ADR 0035 §3, or the Domain::bands box): worst of max|dT|/1.0 K, max|dc^2|/c^2 / 9.4 %, max|dc_v|/c_v / 8.5 % (the band statement of ADR 0035 §2; the T3 §7 rows are not claimed in a band); limit 1",
            ratio, 1.0, std::to_string(st[3][0].n) + " in-band states");
    rep.add("accuracy.band_stability", "accuracy",
            "transition-band states with c^2 <= 0 or c_v <= 0 (ADR 0035 §2: every band state stable); limit 0",
            static_cast<double>(band_unstable), 0.0);
    for (std::size_t k = 0; k < 3; ++k) {
      if (band_by_T[k][0].n == 0) continue;
      rep.notes.emplace_back(std::string("band.") + band_T_names[k],
                             std::to_string(band_by_T[k][0].n) + " states: max |dT| " + std::to_string(band_by_T[k][0].max) +
                                 " K, max |dc2|/c2 " + std::to_string(band_by_T[k][1].max) + ", max |dcv|/cv " +
                                 std::to_string(band_by_T[k][2].max));
    }
  }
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
      // limits: same-protocol IF97 jump + 2 x the error each side may have, min(claim, T3 target), so
      // that a header larger than the targets cannot widen the limit (s: the g row / T, P7.3)
      const Targets tg;
      const double T_ip = sur.evaluate(pts[k].rho, pts[k].e).T;
      const double s_tg = g_target(T_ip) / T_ip;
      const double lim[6] = {jt.s + 2.0 * std::min(cl.s_abs, s_tg), jt.T + 2.0 * std::min(cl.T_abs, tg.T_abs),
                             jt.p + 2.0 * std::min(cl.p_rel_rhoc2, tg.p_rel_rhoc2), jt.c2 + 2.0 * std::min(cl.c2_rel, tg.c2_rel),
                             jt.cv + 2.0 * std::min(cl.cv_rel, tg.cv_rel), jt.jet[3] + 2.0 * std::min(cl.third_rel, tg.grad_c2_rel)};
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
    const std::string note_tail = ", steps 1e-4/1e-5/1e-6 in (ln rho, e/E0), minimum over the ladder; limit = same-protocol IF97 jump + 2 x min(claim, T3 target) (third: the third-derivative row, 5e-2)";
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
// transition bands: error profiles along isobars through every declared band (e.g. region 1 -> 3).
// States classified as band states (is_band_state) are held to BandTargets, the others to Targets.
template <EosSurrogate S>
void check_band_profile(const S& sur, Report& rep, const Targets& tg = {}, const BandTargets& btg = {}) {
  const Domain dom = sur.domain();
  if (dom.bands.empty()) return;
  Table tb;
  tb.name = "band_profile";
  tb.columns = {"T", "p", "in_band", "ds", "dT", "dp_rel", "dc2_rel", "dcv_rel"};
  double worst_band = 0.0, worst_single = 0.0;
  std::size_t n = 0, nb = 0;
  for (const auto& b : dom.bands)
    for (double pf : {0.05, 0.4, 0.95})
      for (int i = 0; i <= 120; ++i) {
        const double T = std::max(b[0], dom.T_lo) + (std::min(b[1], dom.T_hi) - std::max(b[0], dom.T_lo)) * i / 120.0;
        const double ps = T < if97ns::Tc ? if97ns::psat(T) : 0.0;
        const double p = std::max(ps, dom.p_lo) + pf * (dom.p_hi - std::max(ps, dom.p_lo));
        const auto t = truth_pT(dom.phase, p, T);
        if (!t || !in_domain(dom, p, T, t->pt.rho)) continue;
        const EosPoint o = sur.evaluate(t->pt.rho, t->pt.e);
        const bool band = is_band_state(sur, dom, t->pt);
        double& worst = band ? worst_band : worst_single;
        if (o.status != Status::in_table) {
          worst = std::numeric_limits<double>::infinity();
          continue;
        }
        const EosPoint& q = t->pt;
        const double e[5] = {std::abs(o.s - q.s), std::abs(o.T - q.T), std::abs(o.p - q.p) / (q.rho * q.c2),
                             std::abs(o.c2 - q.c2) / q.c2, std::abs(1.0 / o.T_e - 1.0 / q.T_e) * q.T_e};
        if (band) {
          worst = std::max({worst, e[1] / btg.T_abs, e[3] / btg.c2_rel, e[4] / btg.cv_rel});
          ++nb;
        } else {
          worst = std::max({worst, e[1] / tg.T_abs, e[2] / tg.p_rel_rhoc2, e[3] / tg.c2_rel, e[4] / tg.cv_rel});
        }
        tb.rows.push_back({T, p, band ? 1.0 : 0.0, e[0], e[1], e[2], e[3], e[4]});
        ++n;
      }
  rep.tables.push_back(tb);
  rep.add("accuracy.band_profile", "accuracy",
          "isobar profiles through the declared bands (3 pressures x 121 temperatures), band states: worst error / band statement of ADR 0035 §2 (T, c2, cv); limit 1",
          worst_band, 1.0, std::to_string(nb) + " band states of " + std::to_string(n));
  rep.add("accuracy.band_profile_outside", "accuracy",
          "same profiles, states outside the band: worst error / T3 §7 target (T, p, c2, cv); limit 1",
          worst_single, 1.0, std::to_string(n - nb) + " states");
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

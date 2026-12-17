#pragma once
// IF97 as a reference "surrogate" (satisfies EosSurrogate) and as the truth evaluator of the suite.
//
// Reference surrogate: evaluate(rho,e) inverts e(rho,T) with the IF97 equation of the phase
// (liquid: region 1 for T <= 623.15 K, region 3 above; vapour: region 2 / metastable eq. 18 /
// region 5 / region 3 above B23) through stdg::eos::if97::evaluate_rho_e. The suite compares it
// with the truth route evaluate_pT / evaluate_rhoT (a different code path), so the reference run
// measures the inversion round trip, the jet construction and the equation switches, and shows
// that every check is able to pass on an exact model.
// Status mapping: Validity::stable/metastable -> in_table, extrapolated -> extended,
// unstable or any failure -> invalid.

#include <cmath>
#include <optional>
#include <string>
#include <vector>

#include "eos_surrogate.hpp"
#include "jet.hpp"
#include "stdg/eos/if97/if97.hpp"

namespace stdg::eos::verify {

namespace if97ns = stdg::eos::if97;

[[nodiscard]] inline Status status_from(if97ns::Validity v) {
  switch (v) {
    case if97ns::Validity::stable:
    case if97ns::Validity::metastable: return Status::in_table;
    case if97ns::Validity::extrapolated: return Status::extended;
    case if97ns::Validity::unstable: return Status::invalid;
  }
  return Status::invalid;
}

[[nodiscard]] inline bool all_finite(const EosPoint& o) {
  const double v[] = {o.T, o.p, o.s, o.g, o.c2, o.T_rho, o.T_e, o.p_rho, o.p_e, o.g_rho, o.g_e};
  for (double x : v)
    if (!std::isfinite(x)) return false;
  for (int i = 0; i <= 3; ++i)
    for (int j = 0; i + j <= 3; ++j)
      if (!std::isfinite(o.sj(i, j))) return false;
  return true;
}

/// Phase-wise reference/truth. `phase` is "liquid" or "vapour".
class If97Reference {
public:
  explicit If97Reference(std::string phase) : phase_(std::move(phase)) {}

  [[nodiscard]] std::string name() const { return "IF97-reference-" + phase_; }

  /// The reference is exact up to the iteration tolerance of evaluate_rho_e (steps <= 4 eps|x|,
  /// if97_solve.cpp) amplified by the condition of the inversion. For T this is
  /// 4 eps * (T / (e_T dT)) ~ 4 eps; p = rho^2 f_rho then carries the liquid stiffness
  /// rho c^2 / p up to ~1e5 (50 MPa/ 1e9 Pa at 1 bar), so the claims below are 4 eps times these
  /// condition numbers rounded up to the next power of 10 (documented derivation; the suite
  /// prints the measured values next to them).
  [[nodiscard]] ClaimedErrors claimed() const {
    ClaimedErrors c;
    c.source = "round-off floor of the inverse iteration (4 eps x condition numbers)";
    c.s_abs = 1e-9;
    c.T_abs = 1e-9;
    c.p_rel_rhoc2 = 1e-10;
    c.c2_rel = 1e-8;
    c.cv_rel = 1e-8;
    c.g_abs = 1e-6;
    c.third_rel = 1e-6;
    c.consistency_rel = 1e-9;
    c.jet_order = 3;
    c.extension_order = 2;
    return c;
  }

  [[nodiscard]] Domain domain() const {
    Domain d;
    d.phase = phase_;
    d.convex = false;
    if (phase_ == "liquid") {
      d.T_lo = 273.16;
      d.T_hi = 646.0;
      d.p_lo = 0.0;
      d.p_hi = 25.0e6;
      d.bands.push_back({if97ns::T_13 - 30.0, 646.0});  // region 1 -> 3 transition band (T3 R9.4: tens of kelvin)
    } else {
      d.T_lo = 273.16;
      d.T_hi = 1000.0;
      d.p_lo = 100.0;
      d.p_hi = 25.0e6;
    }
    return d;
  }

  /// Region routing is ambiguous in a thin layer: a state of region 3 just above T = 623.15 K is
  /// also a (slightly colder) state of region 1, and evaluate(rho, e) returns the region-1 solution
  /// (T <= 623.15 K). The two differ by the documented IF97 1/3 inconsistency (release Table 43:
  /// s up to 0.042 J/(kg K)). Such samples are excluded from the accuracy statistics and reported
  /// separately against that bound (see check_accuracy).
  [[nodiscard]] bool routing_ambiguous(double T_truth, const EosPoint& got) const {
    return phase_ == "liquid" && T_truth > if97ns::T_13 && got.T <= if97ns::T_13;
  }
  /// Same layer seen from the inverse e(rho,p): region 1 also has a root p1(rho,T) = p with T <= T_13
  /// although the (p,T) truth lies in region 3 (p increases with T there).
  [[nodiscard]] bool routing_ambiguous_rho_p(double T_truth, double rho, double p) const {
    if (phase_ != "liquid" || !(T_truth > if97ns::T_13)) return false;
    auto r1 = if97ns::evaluate_rhoT(if97ns::Equation::region1, rho, if97ns::T_13);
    return r1 && r1->props.p >= p;
  }
  static constexpr double routing_layer_s_limit = 0.042;  ///< release R7-97 Table 43, regions 1/3, max over the layer

  [[nodiscard]] EosPoint evaluate(double rho, double e) const {
    int region = -1;
    return evaluate_region(rho, e, region);
  }

  /// Index of the IF97 equation that solved (rho,e) (-1: none). Equations differ by the documented
  /// inconsistency (release Table 43), so finite-difference stencils must not straddle two of them.
  [[nodiscard]] int region_of(double rho, double e) const {
    int region = -1;
    (void)evaluate_region(rho, e, region);
    return region;
  }

  /// State at (rho,T) with the same equation routing as evaluate(): liquid region 1 (T <= T_13) / 3;
  /// vapour region 2, or region 3 where region 2 would lie above B23.
  [[nodiscard]] stdg::eos::Expected<if97ns::State, if97ns::Error> state_rhoT(double rho, double T) const {
    using if97ns::Equation;
    if (phase_ == "liquid") return if97ns::evaluate_rhoT(T <= if97ns::T_13 ? Equation::region1 : Equation::region3, rho, T);
    auto r2 = if97ns::evaluate_rhoT(Equation::region2, rho, T);
    if (r2 && T >= if97ns::T_13 && r2->props.p > if97ns::p_b23(T) && T <= if97ns::T_23_max)
      if (auto r3 = if97ns::evaluate_rhoT(Equation::region3, rho, T)) return r3;
    return r2;
  }

  [[nodiscard]] EosPoint evaluate_region(double rho, double e, int& region) const {
    region = -1;
    EosPoint bad;
    bad.status = Status::invalid;
    bad.rho = rho;
    bad.e = e;
    if (!std::isfinite(rho) || !std::isfinite(e) || !(rho > 0.0)) return bad;
    using if97ns::Equation;
    std::optional<if97ns::State> st;
    if (phase_ == "liquid") {
      auto r1 = if97ns::evaluate_rho_e(Equation::region1, rho, e);
      if (r1 && r1->props.T <= if97ns::T_13) {
        st = *r1;
      } else {
        auto r3 = if97ns::evaluate_rho_e(Equation::region3, rho, e);
        if (r3) st = *r3;
        else if (r1) st = *r1;
      }
    } else {
      auto r2 = if97ns::evaluate_rho_e(Equation::region2, rho, e);
      if (r2 && r2->props.T > if97ns::T_25) {
        auto r5 = if97ns::evaluate_rho_e(Equation::region5, rho, e);
        if (r5) st = *r5;
      } else if (r2 && !(r2->props.T >= if97ns::T_13 && r2->props.p > if97ns::p_b23(r2->props.T) &&
                         r2->props.T <= if97ns::T_23_max)) {
        st = *r2;
        if (r2->validity != if97ns::Validity::stable && r2->props.p <= if97ns::p_meta_max) {
          auto rm = if97ns::evaluate_rho_e(Equation::region2_meta, rho, e);
          if (rm && status_from(rm->validity) == Status::in_table) st = *rm;
        }
      } else {
        auto r3 = if97ns::evaluate_rho_e(Equation::region3, rho, e);
        if (r3) st = *r3;
        else if (r2) st = *r2;
      }
    }
    if (!st) return bad;
    // the solved state must reproduce the input (guards against clamped / failed inversions)
    if (!(std::abs(st->props.rho - rho) <= 1e-6 * rho) || !(std::abs(st->props.u - e) <= 1e-6 * (std::abs(e) + 1.0e5))) return bad;
    region = static_cast<int>(st->equation);
    EosPoint o = point_from_helmholtz(st->helmholtz);
    o.rho = rho;
    o.e = e;
    o.status = status_from(st->validity);
    if (!all_finite(o) || !(o.T > 0.0) || !(o.T_e > 0.0) || !(o.c2 > 0.0)) {
      o.status = Status::invalid;
    }
    // "extended" is the library's extrapolation of an IF97 equation; it is only meaningful inside the
    // release's overall range of validity (0 <= p <= 100 MPa, T <= 1073.15 K, release R7-97 Sec. 1);
    // absurd inputs whose extrapolation lands elsewhere (|p| ~ 1e8 MPa) are invalid
    if (o.status == Status::extended &&
        !(o.p >= 0.0 && o.p <= 100.0e6 * (1.0 + 1e-9) && o.T <= if97ns::T_25 * (1.0 + 1e-9)))
      o.status = Status::invalid;
    return o;
  }


  /// Inverse e(rho,p): roots of p(rho,T) = p on a 0.25 K grid of the equation of the phase
  /// (liquid: region 1 up to 623.15 K, region 3 above, T <= 647 K; vapour: region 2, T <= 1073.15 K), refined by bisection.
  /// p(T) at fixed rho has extrema where (dp/dT)_rho = 0 (liquid near 4 degC): the roots are grouped by
  /// the monotone interval ("basin") they lie in. With a guess the root in the guess's basin is returned,
  /// without a guess the root with the lowest T.
  [[nodiscard]] InverseResult inverse_e(double rho, double p, double e_guess) const {
    using if97ns::Equation;
    const double Tmax = phase_ == "liquid" ? 647.0 : if97ns::T_25;
    struct Node { double T, f, dpdT, u; bool ok; };
    std::vector<Node> g;
    for (double T = if97ns::T_min; T <= Tmax; T += 0.25) {
      auto st = state_rhoT(rho, T);
      Node n{T, 0, 0, 0, false};
      if (st && st->validity != if97ns::Validity::unstable) {
        n.ok = true;
        n.f = st->props.p - p;
        n.dpdT = st->props.dpdT_rho;
        n.u = st->props.u;
      }
      g.push_back(n);
    }
    // basin index of grid node i: number of sign changes of dpdT before it
    std::vector<int> basin(g.size(), 0);
    for (std::size_t i = 1; i < g.size(); ++i)
      basin[i] = basin[i - 1] + ((g[i].ok && g[i - 1].ok && ((g[i].dpdT < 0) != (g[i - 1].dpdT < 0))) ? 1 : 0);
    int guess_basin = -1;
    if (std::isfinite(e_guess))
      for (std::size_t i = 1; i < g.size(); ++i)
        if (g[i].ok && g[i - 1].ok && (g[i - 1].u - e_guess) * (g[i].u - e_guess) <= 0.0) guess_basin = basin[i];
    for (std::size_t i = 1; i < g.size(); ++i) {
      if (!g[i].ok || !g[i - 1].ok) continue;
      if ((g[i - 1].f < 0) == (g[i].f < 0) && g[i].f != 0.0) continue;
      if (guess_basin >= 0 && basin[i] != guess_basin) continue;
      double a = g[i - 1].T, b = g[i].T, fa = g[i - 1].f;
      for (int it = 0; it < 90; ++it) {
        const double m = 0.5 * (a + b);
        auto st = state_rhoT(rho, m);
        if (!st) break;
        const double fm = st->props.p - p;
        if ((fa < 0) == (fm < 0)) { a = m; fa = fm; } else b = m;
      }
      auto st = state_rhoT(rho, 0.5 * (a + b));
      if (!st) break;
      InverseResult res;
      res.e = st->props.u;
      res.status = status_from(st->validity);
      return res;
    }
    return InverseResult{};
  }

  /// Equation boundaries inside the phase: liquid region 1/3 (T = 623.15 K), vapour region 2/3
  /// (B23) and 2/5 (T = 1073.15 K).
  [[nodiscard]] std::vector<InterfacePoint> interfaces() const {
    std::vector<InterfacePoint> out;
    auto add = [&](double rho, double T, const char* label, bool level_is_p_minus_b23,
                   bool level_is_T) {
      auto st = if97ns::evaluate_rhoT(phase_ == "liquid" ? if97ns::Equation::region1
                                                          : if97ns::Equation::region2,
                                      rho, T);
      if (!st) return;
      EosPoint o = point_from_helmholtz(st->helmholtz);
      InterfacePoint ip;
      ip.rho = rho;
      ip.e = o.e;
      ip.label = label;
      ip.kind = InterfaceKind::equation;
      if (level_is_T) {
        ip.phi_rho = o.T_rho;
        ip.phi_e = o.T_e;
      } else if (level_is_p_minus_b23) {
        const double h = 1e-3;
        const double b = (if97ns::p_b23(T + h) - if97ns::p_b23(T - h)) / (2.0 * h);
        ip.phi_rho = o.p_rho - b * o.T_rho;
        ip.phi_e = o.p_e - b * o.T_e;
      }
      out.push_back(ip);
    };
    if (phase_ == "liquid") {
      for (double p : {17.0e6, 18.5e6, 20.0e6, 22.0e6, 24.0e6}) {
        auto st = if97ns::evaluate_pT(if97ns::Equation::region1, p, if97ns::T_13);
        if (st) add(st->props.rho, if97ns::T_13, "liquid region1/3 (T=623.15 K)", false, true);
      }
    } else {
      for (double T : {630.0, 660.0, 700.0, 760.0, 820.0}) {
        // a point on B23 from the region-2 side
        const double p = if97ns::p_b23(T);
        auto st = if97ns::evaluate_pT(if97ns::Equation::region2, p, T);
        if (st) add(st->props.rho, T, "vapour region2/3 (B23)", true, false);
      }
      for (double p : {0.1e6, 1.0e6, 5.0e6, 10.0e6, 20.0e6}) {
        auto st = if97ns::evaluate_pT(if97ns::Equation::region2, p, if97ns::T_25);
        if (st) add(st->props.rho, if97ns::T_25, "vapour region2/5 (T=1073.15 K)", false, true);
      }
    }
    return out;
  }

private:
  std::string phase_;
};

static_assert(EosSurrogate<If97Reference>);
static_assert(HasInterfaces<If97Reference>);
static_assert(HasInverse<If97Reference>);

// ------------------------------------------------------------------------------------ truth

/// Independent truth evaluation at (p,T) for a phase: IF97 stable equation of the phase, route
/// evaluate_pT (Gibbs regions) / evaluate_pT(region3, branch) -- not the (rho,e) inversion.
struct Truth {
  EosPoint pt;
  if97ns::Equation eq = if97ns::Equation::region1;
  double cv = 0.0;
  double w2 = 0.0;  ///< c^2 from the IF97 Properties (independent route)
};

[[nodiscard]] inline std::optional<Truth> truth_pT(const std::string& phase, double p, double T) {
  using if97ns::Equation;
  const bool liquid = phase == "liquid";
  Equation eq;
  if (T > if97ns::T_25) eq = Equation::region5;
  else if (T <= if97ns::T_13) eq = liquid ? Equation::region1 : Equation::region2;
  else {
    // above 623.15 K: region 3 versus 1/2 by the stable region of (p,T)
    if (T > if97ns::T_23_max) eq = Equation::region2;
    else if (p > if97ns::p_b23(T)) eq = Equation::region3;
    else eq = Equation::region2;
    if (liquid) eq = Equation::region3;
  }
  Expected<if97ns::State, if97ns::Error> st = unexpected(if97ns::Error::invalid_input);
  if (eq == Equation::region3)
    st = if97ns::evaluate_pT(eq, p, T, liquid ? if97ns::Branch::liquid : if97ns::Branch::vapour);
  else
    st = if97ns::evaluate_pT(eq, p, T);
  if (!st) return std::nullopt;
  Truth t;
  t.pt = point_from_helmholtz(st->helmholtz);
  t.pt.status = Status::in_table;
  t.pt.rho = st->props.rho;
  t.eq = eq;
  t.cv = st->props.cv;
  t.w2 = st->props.w2;
  return t;
}

}  // namespace stdg::eos::verify

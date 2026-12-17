#pragma once
// Runtime EOS, candidate (B): Helmholtz surrogate f(rho, T) (PLAN.md D4, T3 Sect. 4).
// WP L2-C (issue #54). Design notes and measurements: docs/eos/surrogate-b.md.
//
// The solver's unknowns give (rho, e); the potential lives in (rho, T). Two ways to close
// the gap are provided:
//
//   (i)  helmholtz_eos::eval(rho, e [, T_start]): inner solve of e_B(rho, T) = e per
//        evaluation (inversion.hpp; exact stopping conditions), then all outputs and their
//        derivatives in (rho, e) by the implicit function theorem at the returned T
//        (thermo.hpp). Without T_start the start value comes from the table geometry only
//        (stateless: the result is a function of (rho, e)). With T_start the solve is
//        warm-started. Where T(rho, e) is unique, the warm result differs from the stateless
//        one at round-off level only (a few spacings of T). Where it is not unique the
//        evaluation is invalid whichever solution a solve reaches, see "Uniqueness" below.
//
//   Uniqueness of T(rho, e). e_B(rho, .) is increasing where c_v > 0. The tables are fits
//   to IF97 (c_v > 0) on their in_table set, but in a band blended in T on an extension a
//   blend of two patches can have c_v < 0 at some temperatures (production liquid table:
//   L1b/R3L band, 610-614 K at 750-756 kg/m^3, ~75 MPa), and then e_B = e has three
//   solutions for e in a narrow range. A solution found in a temperature band at an
//   `extended` state is therefore checked: the solutions of e_B(rho, .) = e on the band are
//   counted exactly along the line (line.hpp). More than one: status invalid (no unique
//   solution on the declared set) and `stability_lost` (ADR 0019 indicator). Outside the
//   bands e_B(rho, .) is the potential of one patch, and its monotonicity on the declared
//   set is a property of the table (to be gated by the producer, PR #72).
//
//   (ii) helmholtz_eos::natural(rho, T): one evaluation in the natural variables, for a
//        formulation that carries T as an additional unknown with the algebraic constraint
//        e - e_B(rho, T) = 0 (energy_constraint).
//
// Scalar types: eval/natural are templates on the scalar S (real, first-order dual numbers,
// std::complex for complex-step tests). For S != real the inner solve runs on the real
// values and one Newton step in S-arithmetic transfers the first-order part to T; outputs
// are then exact to first order in the non-real part.

#include <algorithm>
#include <array>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <limits>
#include <span>
#include <vector>

#include "stdg/cheb/runtime.hpp"
#include "stdg/eos/surrogate_b/inversion.hpp"
#include "stdg/eos/surrogate_b/line.hpp"
#include "stdg/eos/surrogate_b/table.hpp"
#include "stdg/eos/surrogate_b/thermo.hpp"

namespace stdg::eos::surrogate_b {

/// p(rho, e) with first and second partial derivatives and the evaluation status: the
/// quantities the L1-A EOS concept asks for (stdg/euler/eos.hpp).
struct pressure_point {
  real p = 0, p_rho = 0, p_e = 0, p_rhorho = 0, p_rhoe = 0, p_ee = 0;
  status st = status::invalid;
};

/// Result of the inner solve.
struct temperature_result {
  status st = status::invalid;
  real T = nan_v;
  int evaluations = 0;  ///< potential evaluations spent (start samples and uniqueness check included)
  root_stop stop = root_stop::none;  ///< stopping condition of the solve
  bool not_unique = false;  ///< invalid because e_B(rho, .) = e has more than one solution
};

/// Result of the inverse in (rho, p).
struct pressure_inverse {
  status st = status::invalid;  ///< status of the selected solution
  real e = nan_v;               ///< e_B(rho, T) at the selected solution
  real T = nan_v;               ///< the selected solution
  int roots = 0;                ///< solutions of p_B(rho, T) = p on the declared line (a tangency counts twice)
  std::array<real, 8> solutions{};    ///< the first solutions in increasing T (NaN where unsolved)
  std::array<status, 8> statuses{};   ///< their statuses
  std::size_t listed = 0;             ///< entries of solutions / statuses filled
  int evaluations = 0;  ///< potential evaluations spent
};

/// Residual of the constraint of option (ii), r = e - e_B(rho, T), with its partials.
template <class S>
struct constraint {
  status st = status::invalid;
  S r{};
  S r_rho{};  ///< -(de_B/drho)_T
  S r_e{};    ///< 1
  S r_T{};    ///< -c_v
};

namespace detail {

/// Value of a band curve (Chebyshev coefficients in u) at u, continued beyond [-1, 1] by
/// its order-3 expansion at the clamped point, as eval_patch does (T3 D10.1). Only used
/// with |u| <= 1 + dmax_u.
[[nodiscard]] inline real curve_value(const std::vector<real>& coef, real u) noexcept {
  const real uc = u > 1 ? real{1} : (u < -1 ? real{-1} : u);
  std::array<real, 4 * max_terms> rows;
  cheb::detail::basis_jets_kernel(uc, coef.size(), 3, rows.data());
  std::array<real, 4> g;
  curve_series(coef, rows.data(), coef.size(), u - uc, u != uc, g);
  return g[0];
}

/// Temperature at which patch P is entered at density coordinate q (a point inside the
/// band if there is one, else inside its declared extension). Uses the band curves only;
/// the search runs over u in [-1, 1].
[[nodiscard]] inline bool band_start(const patch& P, real q, real& T) noexcept {
  const auto curve = [](const std::vector<real>& c, real u) { return cheb::eval(std::span<const real>(c), u); };
  if (P.shear == shear_axis::in_temperature) {
    // u is fixed by the density; the band centre is a temperature.
    real u = (q - P.u0) / P.hu;
    if (!(std::abs(u) <= real{1} + P.dmax_u)) return false;
    // Outside [-1, 1] start from the centre at the nearest edge (a valid evaluation point
    // or not: the caller checks the status).
    u = u > 1 ? real{1} : (u < -1 ? real{-1} : u);
    T = curve(P.a, u);
    return true;
  }
  // u is affine in T; find u in [-1, 1] with |q - a(u)| <= w(u) by bisection on the sign
  // of q - a(u). The loop ends on the exact geometric condition "inside the band".
  const auto g = [&](real u) { return q - curve(P.a, u); };
  const auto inside = [&](real u, real width) { return std::abs(g(u)) <= width * curve(P.w, u); };
  real lo = -1, hi = 1;
  const real glo = g(lo), ghi = g(hi);
  if ((glo < 0) == (ghi < 0)) {
    // The centre line does not cross q: take the middle or an end if the band (or its
    // declared extension) contains q there.
    for (const real width : {real{1}, real{1} + P.dmax_x})
      for (const real u : {real{0}, real{-1}, real{1}})
        if (inside(u, width)) {
          T = P.u0 + P.hu * u;
          return true;
        }
    return false;
  }
  for (;;) {
    const real m = lo + (hi - lo) / 2;
    if (inside(m, 1) || !(m > lo && m < hi)) {
      T = P.u0 + P.hu * m;
      return true;
    }
    if ((g(m) < 0) == (glo < 0)) lo = m;
    else hi = m;
  }
}

/// Start values in the declared u-extension of a patch sheared in density: on each side
/// (u < -1 and u > 1) the first of the inner end, the middle and the outer end of the
/// extension interval at which q lies inside the continued band (with its declared
/// extension 1 + dmax_x). Along a line of constant density the declared set need not be
/// connected; these reach a piece that lies in the u-extension only (e.g. compressed liquid
/// below the lowest table temperature). Returns the number of values written to T (0-2).
[[nodiscard]] inline int extension_starts(const patch& P, real q, std::array<real, 2>& T) noexcept {
  if (P.shear != shear_axis::in_density || !(P.dmax_u > 0)) return 0;
  int n = 0;
  for (const real side : {real{-1}, real{1}})
    for (const real u : {side, side * (real{1} + P.dmax_u / 2), side * (real{1} + P.dmax_u)})
      if (std::abs(q - curve_value(P.a, u)) <= (real{1} + P.dmax_x) * curve_value(P.w, u)) {
        T[static_cast<std::size_t>(n++)] = P.u0 + P.hu * u;
        break;
      }
  return n;
}

/// CGL nodes (Chebyshev extreme points, stdg::cheb convention) of degree N on [a, b], increasing. out holds N + 1.
inline void line_nodes(real a, real b, std::size_t N, real* out) noexcept {
  const real mid = a + (b - a) / 2, half = (b - a) / 2;
  for (std::size_t j = 0; j <= N; ++j) out[j] = j == 0 ? a : (j == N ? b : mid - half * cheb::detail::cos_pi_frac_rt(N, j));
}

/// Largest number of Chebyshev terms of a patch in any series (potential, band curves).
[[nodiscard]] inline std::size_t terms(const patch& P) noexcept {
  std::size_t n = P.nx;
  for (const std::size_t m : {P.ny, P.a.size(), P.w.size()}) n = m > n ? m : n;
  return n;
}

}  // namespace detail

class helmholtz_eos {
public:
  /// The table must outlive the EOS object (it is referenced, not copied). Throws
  /// contract_violation on a malformed table.
  explicit helmholtz_eos(const phase_table& table) : table_(&table) { validate(table); }
  /// A temporary table would dangle.
  explicit helmholtz_eos(const phase_table&& table) = delete;

  [[nodiscard]] const phase_table& table() const noexcept { return *table_; }

  // ---------------------------------------------------------------- natural variables
  /// Option (ii): state at (rho, T) in one evaluation of the potential.
  template <class S>
  [[nodiscard]] natural_state<S> natural(const S& rho, const S& T) const noexcept {
    jet<S, 3> F;
    const status g = eval_table(*table_, rho, T, F);
    return make_natural_state(g, F, rho, T);
  }

  /// Option (ii): constraint residual e - e_B(rho, T) and its partial derivatives, from a
  /// state already evaluated by natural().
  template <class S>
  [[nodiscard]] static constraint<S> energy_constraint(const natural_state<S>& n, const S& e) noexcept {
    constraint<S> c;
    c.st = n.st;
    c.r = e - n.e;
    c.r_rho = -n.e_rho;
    c.r_e = S(real{1});
    c.r_T = -n.cv;
    return c;
  }

  /// e_B(rho, T) - e and c_v from derivatives up to second order (inner-iteration kernel).
  /// The tag is the geometric status of the evaluation.
  [[nodiscard]] root_sample energy_sample(real rho, real T, real e) const noexcept {
    jet<real, 2> F;
    root_sample s;
    const status g = eval_table(*table_, rho, T, F);
    if (g == status::invalid) return s;
    s.r = F.value() - T * F(0, 1) - e;
    s.dr = -T * F.d(0, 2);
    s.valid = std::isfinite(s.r) && std::isfinite(s.dr);
    s.tag = static_cast<int>(g);
    return s;
  }

  // ---------------------------------------------------------------- inner solve
  /// Stateless T(rho, e): start values from the table geometry (one per patch whose band
  /// contains rho; if the solve from them fails, one per patch whose declared extension
  /// does);
  /// the one with the smallest |e_B - e| among those with c_v > 0 starts the solve, the
  /// others contribute to the bracket. The result is a function of (rho, e) only.
  [[nodiscard]] temperature_result temperature(real rho, real e) const noexcept {
    temperature_result out;
    if (!(rho > 0) || !std::isfinite(e)) return out;
    // Start values inside the bands. If none can be evaluated or the solve from them
    // fails, start values in the declared u-extensions (extension_starts).
    for (const bool extension : {false, true}) {
      const real inf = std::numeric_limits<real>::infinity();
      real lo = -inf, hi = inf, T0 = 0;
      root_sample s0;
      const auto consider = [&](real Tc) {
        const root_sample s = energy_sample(rho, Tc, e);
        ++out.evaluations;
        if (!s.valid) return;
        if (s.r < 0 && Tc > lo) lo = Tc;
        if (s.r > 0 && Tc < hi) hi = Tc;
        // The start: a sample with c_v > 0 if there is one (Newton needs it), then the
        // smallest |e_B - e|.
        const bool better = !s0.valid || ((s.dr > 0) == (s0.dr > 0) ? std::abs(s.r) < std::abs(s0.r) : s.dr > 0);
        if (better) {
          s0 = s;
          T0 = Tc;
        }
      };
      for (const patch& P : table_->patches) {
        const real q = P.dens == density_coordinate::log_rho ? std::log(rho) : rho;
        if (!extension) {
          real Tc = 0;
          if (detail::band_start(P, q, Tc)) consider(Tc);
        } else {
          std::array<real, 2> Tc{};
          const int n = detail::extension_starts(P, q, Tc);
          for (int k = 0; k < n; ++k) consider(Tc[static_cast<std::size_t>(k)]);
        }
      }
      if (!s0.valid) continue;
      const temperature_result r = finish(rho, e, T0, s0, lo, hi, out);
      if (r.st != status::invalid || r.not_unique) return r;
      out.evaluations = r.evaluations;
    }
    return out;
  }

  /// Warm-started T(rho, e) from T_start (the temperature of the last accepted state at
  /// this node). Falls back to the stateless start if T_start cannot be evaluated or the
  /// solve from it fails. Where T(rho, e) is not unique (checked as for the stateless
  /// solve) the result is invalid, as the stateless one: no start value selects a branch.
  [[nodiscard]] temperature_result temperature(real rho, real e, real T_start) const noexcept {
    temperature_result out;
    if (!(rho > 0) || !std::isfinite(e)) return out;
    const root_sample s0 = energy_sample(rho, T_start, e);
    ++out.evaluations;
    if (s0.valid) {
      const real inf = std::numeric_limits<real>::infinity();
      out = finish(rho, e, T_start, s0, -inf, inf, out);
      if (out.st != status::invalid || out.not_unique) return out;
    }
    temperature_result cold = temperature(rho, e);
    cold.evaluations += out.evaluations;
    return cold;
  }

  // ---------------------------------------------------------------- option (i)
  /// State at (rho, e), stateless.
  template <class S>
  [[nodiscard]] state<S> eval(const S& rho, const S& e) const noexcept {
    return assemble(rho, e, temperature(value_of(rho), value_of(e)));
  }
  /// State at (rho, e), warm-started from T_start.
  template <class S>
  [[nodiscard]] state<S> eval(const S& rho, const S& e, real T_start) const noexcept {
    return assemble(rho, e, temperature(value_of(rho), value_of(e), T_start));
  }

  /// Batched stateless evaluation; the three spans have equal length.
  void eval(std::span<const real> rho, std::span<const real> e, std::span<state<real>> out) const {
    expects(rho.size() == e.size() && e.size() == out.size(), "surrogate_b: span sizes differ");
    for (std::size_t k = 0; k < rho.size(); ++k) out[k] = eval(rho[k], e[k]);
  }
  /// Batched warm-started evaluation from the start values T_start (one real per point:
  /// the temperatures of the last accepted state). T_start is not modified: the caller
  /// copies out[k].T into its start array only when the state is accepted (after an
  /// accepted Newton step, never after a line-search trial or a difference-quotient
  /// evaluation), so that a rejected evaluation leaves no history behind.
  void eval(std::span<const real> rho, std::span<const real> e, std::span<const real> T_start,
            std::span<state<real>> out) const {
    expects(rho.size() == e.size() && e.size() == out.size() && T_start.size() == e.size(),
            "surrogate_b: span sizes differ");
    for (std::size_t k = 0; k < rho.size(); ++k) out[k] = eval(rho[k], e[k], T_start[k]);
  }

  // ---------------------------------------------------------------- L1-A concept
  /// p(rho, e) with first and second partials (stateless).
  [[nodiscard]] pressure_point pressure(real rho, real e) const noexcept {
    const state<real> s = eval(rho, e);
    return {s.p, s.p_rho, s.p_e, s.p_rhorho, s.p_rhoe, s.p_ee, s.st};
  }

  /// T(rho, p) and e(rho, p): the inverse needed for initial and boundary data. The
  /// solutions of p_B(rho, T) = p are counted along the whole declared temperature line at
  /// rho (line.hpp; nodes: CGL nodes (Chebyshev extreme points) of each patch's temperature range
  /// at rho, as many as the patch has terms, plus the band edges) and all are returned in
  /// `solutions` with their statuses. Selected (st, T, e): the only solution, or, if there
  /// are several, the only one that is in_table. Otherwise invalid: no solution, or two
  /// in_table solutions near the density maximum of liquid water, where (dp/dT)_rho changes
  /// sign (e.g. 0.1 MPa, 273.5-276 K); the caller must then give T (natural(rho, T)). Near
  /// ambient conditions the liquid line has a second solution on the supercooled extension
  /// below 273.16 K: that one is extended and is not selected. Not for the inner loop: the
  /// walk costs about 100 potential evaluations.
  [[nodiscard]] pressure_inverse inverse_pressure(real rho, real p) const {
    pressure_inverse out;
    if (!(rho > 0) || !std::isfinite(p)) return out;
    std::vector<real> nodes;
    const real lr = std::log(rho);
    for (const patch& P : table_->patches) {
      const std::size_t N = detail::terms(P);
      real a = 0, b = 0;
      if (P.shear == shear_axis::in_density) {
        a = P.u0 - P.hu * (real{1} + P.dmax_u);
        b = P.u0 + P.hu * (real{1} + P.dmax_u);
      } else {
        const real u = ((P.dens == density_coordinate::log_rho ? lr : rho) - P.u0) / P.hu;
        if (!(std::abs(u) <= real{1} + P.dmax_u)) continue;
        const real c = detail::curve_value(P.a, u), w = detail::curve_value(P.w, u);
        if (!(w > 0)) continue;
        a = c - w * (real{1} + P.dmax_x);
        b = c + w * (real{1} + P.dmax_x);
      }
      if (!(b > 0)) continue;
      if (!(a > 0)) a = std::nextafter(real{0}, real{1});
      const std::size_t first = nodes.size();
      nodes.resize(first + N + 1);
      detail::line_nodes(a, b, N, nodes.data() + first);
    }
    if (table_->blend == blend_coordinate::temperature)
      for (const band& bd : table_->bands) {
        nodes.push_back(bd.lo);
        nodes.push_back(bd.hi);
      }
    std::sort(nodes.begin(), nodes.end());
    nodes.erase(std::unique(nodes.begin(), nodes.end()), nodes.end());
    auto fn = [&](real T) {
      jet<real, 3> F;
      detail::line_sample s;
      if (eval_table(*table_, rho, T, F) == status::invalid) return s;
      const real r2 = rho * rho;
      s.g = r2 * F.d(1, 0);
      s.d = r2 * F.d(1, 1);
      s.dd = r2 * F.d(1, 2);
      s.valid = std::isfinite(s.g) && std::isfinite(s.d) && std::isfinite(s.dd);
      return s;
    };
    detail::line_walk walk(fn, p);
    for (const real T : nodes) walk.node(T);
    const detail::line_census& c = walk.census();
    out.roots = c.roots;
    out.evaluations = c.evaluations;
    // Every solution counted is solved on its monotone piece and classified.
    int in_table = 0;
    std::size_t pick = 0;
    for (std::size_t k = 0; k < c.kept; ++k) {
      const detail::enclosure& x = c.found[k];
      real T = x.lo;
      if (x.lo != x.hi) {
        const real sg = x.g_hi > x.g_lo ? real{1} : real{-1};
        auto r = [&](real t) {
          const detail::line_sample s = fn(t);
          return root_sample{s.valid, sg * (s.g - p), sg * s.d};
        };
        const root_result res = solve_increasing(r, x.lo, r(x.lo), x.lo, x.hi);
        out.evaluations += res.evaluations + 1;
        T = res.found ? res.T : nan_v;
      }
      const natural_state<real> n = natural(rho, T);
      out.solutions[k] = T;
      out.statuses[k] = n.st;
      out.listed = k + 1;
      if (n.st == status::in_table) {
        ++in_table;
        pick = k;
      }
    }
    // The selected solution: the only one, or else the only in_table one.
    if (c.roots == 1 && c.kept == 1) pick = 0;
    else if (!(in_table == 1 && static_cast<std::size_t>(c.roots) == c.kept)) return out;
    if (out.statuses[pick] == status::invalid) return out;
    out.T = out.solutions[pick];
    out.st = out.statuses[pick];
    out.e = natural(rho, out.T).e;
    return out;
  }

  /// e(rho, p) of the L1-A concept: inverse_pressure(rho, p).e, NaN where the solution is
  /// not unique or does not exist (see inverse_pressure).
  [[nodiscard]] real internal_energy(real rho, real p) const { return inverse_pressure(rho, p).e; }

private:
  [[nodiscard]] temperature_result finish(real rho, real e, real T0, const root_sample& s0, real lo,
                                          real hi, temperature_result out) const noexcept {
    const root_result r = solve_increasing([&](real T) { return energy_sample(rho, T, e); }, T0, s0, lo, hi);
    out.evaluations += r.evaluations;
    out.stop = r.stop;
    if (!r.found) {
      out.st = status::invalid;
      out.T = nan_v;
      return out;
    }
    out.T = r.T;
    out.st = status::in_table;  // refined by the full evaluation in assemble()
    if (static_cast<status>(r.tag) == status::extended && !unique_in_band(rho, e, r.T, out.evaluations)) {
      out.st = status::invalid;
      out.T = nan_v;
      out.not_unique = true;
    }
    return out;
  }

  /// Uniqueness check of T(rho, e) for a solution T in a band blended in temperature: the
  /// solutions of e_B(rho, .) = e on the band are counted (line.hpp) at the band's
  /// CGL nodes (Chebyshev extreme points), as many as the largest number of terms of the two
  /// patches plus the degree of the blend weight. Outside the band e_B is the potential of
  /// one patch and increasing (table property), so a solution there and one in the band
  /// cannot both exist: the band count is the count on the whole line.
  [[nodiscard]] bool unique_in_band(real rho, real e, real T, int& evaluations) const noexcept {
    if (table_->blend != blend_coordinate::temperature) return true;
    std::size_t i = 0;
    while (i < table_->bands.size() && !(T > table_->bands[i].lo && T < table_->bands[i].hi)) ++i;
    if (i == table_->bands.size()) return true;
    const band& bd = table_->bands[i];
    std::size_t N = detail::terms(table_->patches[i]);
    const std::size_t N1 = detail::terms(table_->patches[i + 1]);
    N = (N1 > N ? N1 : N) + table_->weight.size() - 1;
    std::array<real, max_terms + 8> nodes;
    detail::line_nodes(bd.lo, bd.hi, N, nodes.data());
    auto fn = [&](real t) {
      jet<real, 3> F;
      detail::line_sample s;
      if (eval_table(*table_, rho, t, F) == status::invalid) return s;
      s.g = F.value() - t * F(0, 1);
      s.d = -t * F.d(0, 2);
      s.dd = -F.d(0, 2) - t * F.d(0, 3);
      s.valid = std::isfinite(s.g) && std::isfinite(s.d) && std::isfinite(s.dd);
      return s;
    };
    detail::line_walk walk(fn, e);
    for (std::size_t k = 0; k <= N; ++k) walk.node(nodes[k]);
    evaluations += walk.census().evaluations;
    return walk.census().roots <= 1;
  }

  template <class S>
  [[nodiscard]] state<S> assemble(const S& rho, const S& e, const temperature_result& t) const noexcept {
    state<S> out;
    out.rho = rho;
    out.e = e;
    out.inner_evaluations = t.evaluations;
    if (t.st == status::invalid) {
      detail::fill_nan(out);
      out.stability_lost = t.not_unique;
      return out;
    }
    S T(t.T);
    if constexpr (!std::same_as<S, real>) {
      // One Newton step in S-arithmetic: transfers the first-order part of (rho, e) to T.
      jet<S, 2> F2;
      if (eval_table(*table_, rho, T, F2) == status::invalid) {
        detail::fill_nan(out);
        return out;
      }
      T = T - (F2.value() - T * F2(0, 1) - e) / (-T * F2.d(0, 2));
    }
    jet<S, 3> F;
    const status g = eval_table(*table_, rho, T, F);
    out = make_state(g, F, rho, T, e);
    out.inner_evaluations = t.evaluations;
    return out;
  }

  const phase_table* table_;
};

}  // namespace stdg::eos::surrogate_b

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
//        warm-started; the result then depends on T_start at round-off level.
//
//   (ii) helmholtz_eos::natural(rho, T): one evaluation in the natural variables, for a
//        formulation that carries T as an additional unknown with the algebraic constraint
//        e - e_B(rho, T) = 0 (energy_constraint).
//
// Scalar types: eval/natural are templates on the scalar S (real, first-order dual numbers,
// std::complex for complex-step tests). For S != real the inner solve runs on the real
// values and one Newton step in S-arithmetic transfers the first-order part to T; outputs
// are then exact to first order in the non-real part.

#include <cmath>
#include <concepts>
#include <cstddef>
#include <limits>
#include <span>

#include "stdg/cheb/runtime.hpp"
#include "stdg/eos/surrogate_b/inversion.hpp"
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
  int evaluations = 0;  ///< order-2 potential evaluations spent (start samples included)
  root_stop stop = root_stop::none;  ///< stopping condition of the solve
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

/// Temperature at which patch P is entered at density coordinate q (a point inside the
/// band if there is one, else inside its declared extension). Uses the band curves only.
[[nodiscard]] inline bool band_start(const patch& P, real q, real& T) noexcept {
  const auto curve = [](const std::vector<real>& c, real u) {
    return cheb::eval(std::span<const real>(c), u);
  };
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

}  // namespace detail

class helmholtz_eos {
public:
  /// The table must outlive the EOS object. Throws contract_violation on a malformed table.
  explicit helmholtz_eos(const phase_table& table, stagnation_rule rule = stagnation_rule::enclosed)
      : table_(&table), rule_(rule) {
    validate(table);
  }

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
  [[nodiscard]] root_sample energy_sample(real rho, real T, real e) const noexcept {
    jet<real, 2> F;
    root_sample s;
    if (eval_table(*table_, rho, T, F) == status::invalid) return s;
    s.r = F.value() - T * F(0, 1) - e;
    s.dr = -T * F.d(0, 2);
    s.valid = std::isfinite(s.r) && std::isfinite(s.dr);
    return s;
  }

  // ---------------------------------------------------------------- inner solve
  /// Stateless T(rho, e): start values from the table geometry (one per patch whose band
  /// contains rho); the one with the smallest |e_B - e| starts the solve, the others
  /// contribute to the bracket. The result is a function of (rho, e) only.
  [[nodiscard]] temperature_result temperature(real rho, real e) const noexcept {
    temperature_result out;
    if (!(rho > 0) || !std::isfinite(e)) return out;
    const real inf = std::numeric_limits<real>::infinity();
    real lo = -inf, hi = inf, T0 = 0;
    root_sample s0;
    for (const patch& P : table_->patches) {
      real Tc = 0;
      const real q = P.dens == density_coordinate::log_rho ? std::log(rho) : rho;
      if (!detail::band_start(P, q, Tc)) continue;
      const root_sample s = energy_sample(rho, Tc, e);
      ++out.evaluations;
      if (!s.valid) continue;
      if (s.r < 0 && Tc > lo) lo = Tc;
      if (s.r > 0 && Tc < hi) hi = Tc;
      if (!s0.valid || std::abs(s.r) < std::abs(s0.r)) {
        s0 = s;
        T0 = Tc;
      }
    }
    if (!s0.valid) return out;
    return finish(rho, e, T0, s0, lo, hi, out);
  }

  /// Warm-started T(rho, e) from T_start (e.g. the temperature of the previous residual
  /// evaluation at this node). Falls back to the stateless start if T_start cannot be
  /// evaluated or the solve from it fails.
  [[nodiscard]] temperature_result temperature(real rho, real e, real T_start) const noexcept {
    temperature_result out;
    if (!(rho > 0) || !std::isfinite(e)) return out;
    const root_sample s0 = energy_sample(rho, T_start, e);
    ++out.evaluations;
    if (s0.valid) {
      const real inf = std::numeric_limits<real>::infinity();
      out = finish(rho, e, T_start, s0, -inf, inf, out);
      if (out.st != status::invalid) return out;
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
  /// Batched warm-started evaluation. T holds the start values on entry and the returned
  /// temperatures on exit (unchanged where the result is invalid); this array is the
  /// history the warm start needs: one real per evaluation point.
  void eval(std::span<const real> rho, std::span<const real> e, std::span<real> T,
            std::span<state<real>> out) const {
    expects(rho.size() == e.size() && e.size() == out.size() && T.size() == e.size(),
            "surrogate_b: span sizes differ");
    for (std::size_t k = 0; k < rho.size(); ++k) {
      out[k] = eval(rho[k], e[k], T[k]);
      if (out[k].st != status::invalid) T[k] = out[k].T;
    }
  }

  // ---------------------------------------------------------------- L1-A concept
  /// p(rho, e) with first and second partials (stateless).
  [[nodiscard]] pressure_point pressure(real rho, real e) const noexcept {
    const state<real> s = eval(rho, e);
    return {s.p, s.p_rho, s.p_e, s.p_rhorho, s.p_rhoe, s.p_ee, s.st};
  }

  /// e(rho, p): the inverse needed for initial and boundary data. Solves p_B(rho, T) = p
  /// on the branch of the table's start temperature (p_T keeps its sign along the solve,
  /// otherwise there is no unique inverse and NaN is returned).
  [[nodiscard]] real internal_energy(real rho, real p) const noexcept {
    if (!(rho > 0) || !std::isfinite(p)) return nan_v;
    for (const patch& P : table_->patches) {
      real Tc = 0;
      const real q = P.dens == density_coordinate::log_rho ? std::log(rho) : rho;
      if (!detail::band_start(P, q, Tc)) continue;
      real sign = 1;
      const auto fn = [&](real T) {
        jet<real, 2> F;
        root_sample s;
        if (eval_table(*table_, rho, T, F) == status::invalid) return s;
        s.r = sign * (rho * rho * F(1, 0) - p);
        s.dr = sign * (rho * rho * F(1, 1));
        s.valid = std::isfinite(s.r) && std::isfinite(s.dr);
        return s;
      };
      root_sample s0 = fn(Tc);
      if (!s0.valid) continue;
      if (s0.dr < 0) {
        sign = -1;
        s0.r = -s0.r;
        s0.dr = -s0.dr;
      }
      const root_result r = solve_increasing(fn, Tc, s0);
      if (!r.found) continue;
      const natural_state<real> n = natural(rho, r.T);
      if (n.st != status::invalid) return n.e;
    }
    return nan_v;
  }

private:
  [[nodiscard]] temperature_result finish(real rho, real e, real T0, const root_sample& s0, real lo,
                                          real hi, temperature_result out) const noexcept {
    const root_result r =
        solve_increasing([&](real T) { return energy_sample(rho, T, e); }, T0, s0, lo, hi, rule_);
    out.evaluations += r.evaluations;
    out.stop = r.stop;
    if (r.found) {
      out.T = r.T;
      out.st = status::in_table;  // refined by the full evaluation in assemble()
    } else {
      out.st = status::invalid;
      out.T = nan_v;
    }
    return out;
  }

  template <class S>
  [[nodiscard]] state<S> assemble(const S& rho, const S& e, const temperature_result& t) const noexcept {
    state<S> out;
    out.rho = rho;
    out.e = e;
    out.inner_evaluations = t.evaluations;
    if (t.st == status::invalid) {
      detail::fill_nan(out);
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
  stagnation_rule rule_;
};

}  // namespace stdg::eos::surrogate_b

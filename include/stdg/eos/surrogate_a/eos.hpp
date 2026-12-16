#pragma once
// Runtime EOS of candidate (A): p(rho, e) with partials, inverse e(rho, p). Owner: WP L2-B (#55).
//
// Inverse e(rho, p) at fixed rho: p(e) is increasing wherever the Gruneisen parameter is
// positive (p_e = rho * Gamma > 0), so
//   * the sign of p(e) - p* places e on the correct side of the root and maintains a
//     bracket [lo, hi];
//   * the Newton step uses the exact derivative p_e of the series;
//   * a step that leaves the bracket (or a non-positive / non-finite p_e) is replaced by
//     bisection; while only one side is known the search moves in the direction fixed by
//     the sign of the residual with doubling steps;
//   * iteration stops when the Newton step is at rounding level, the bracket has collapsed
//     to rounding level, or the best residual stalls with the root bracketed (evaluation
//     noise floor of the series).
// The start is the band centre of the table at this density unless the caller passes a hint.
// No allocation.

#include <algorithm>
#include <cmath>
#include <limits>

#include "stdg/eos/surrogate_a/thermo.hpp"

namespace stdg::eos::surrogate_a {

/// p(rho, e) with partials to second order and the evaluation status.
struct pressure_point {
  real p = 0, p_rho = 0, p_e = 0, p_rhorho = 0, p_rhoe = 0, p_ee = 0;
  eval_status status = eval_status::invalid;
};

struct inverse_result {
  real e = std::numeric_limits<real>::quiet_NaN();
  eval_status status = eval_status::invalid;  ///< status of the final evaluation at e
  int iterations = 0;
  bool converged = false;
  bool bracketed = false;  ///< a sign change of p - p* was found
  real residual = std::numeric_limits<real>::quiet_NaN();  ///< p(rho, e) - p*
};

class entropy_eos {
public:
  explicit entropy_eos(table_view tb) : tb_(tb) {}

  [[nodiscard]] const table_view& table() const noexcept { return tb_; }
  [[nodiscard]] const error_header& errors() const noexcept { return tb_.errors; }

  /// Full state, any scalar X (real, std::complex<real>, dual numbers).
  template <class X>
  [[nodiscard]] thermo_state<X> state(const X& rho, const X& e) const {
    return thermo(tb_, rho, e);
  }

  [[nodiscard]] pressure_point pressure(real rho, real e) const {
    const auto s = thermo<real>(tb_, rho, e);
    return {s.p, s.p_rho, s.p_e, s.p_rhorho, s.p_rhoe, s.p_ee, s.status};
  }

  /// Band-centre energy of the table at density rho (start of the inverse); NaN if no patches.
  [[nodiscard]] real center_energy(real rho) const;

  [[nodiscard]] inverse_result solve_energy(real rho, real p,
                                            real e_hint = std::numeric_limits<real>::quiet_NaN()) const;

  /// e(rho, p); NaN if the solve failed.
  [[nodiscard]] real internal_energy(real rho, real p) const {
    const inverse_result r = solve_energy(rho, p);
    return r.converged ? r.e : std::numeric_limits<real>::quiet_NaN();
  }

private:
  table_view tb_;
};

inline real entropy_eos::center_energy(real rho) const {
  const real q = std::log(rho);
  real best_over = std::numeric_limits<real>::infinity();
  real best_e = std::numeric_limits<real>::quiet_NaN();
  for (const patch_view& pt : tb_.patches) {
    real t = 0, over = 0, ec = 0;
    if (pt.shear == shear_kind::in_energy) {
      const real tt = (q - pt.u0) / pt.hu;
      t = std::clamp(tt, -1.0, 1.0);
      over = std::abs(tt) - 1.0 > 0 ? std::abs(tt) - 1.0 : 0.0;
      ec = clenshaw(pt.a, t);
    } else {
      // centre curve q = a(t): bisection if q is between its end values, else nearest end
      const real aL = clenshaw(pt.a, -1.0) - q, aR = clenshaw(pt.a, 1.0) - q;
      if (aL * aR <= 0.0) {
        real lo = -1.0, hi = 1.0;
        for (int it = 0; it < 200 && hi - lo > 0; ++it) {
          const real mid = 0.5 * (lo + hi);
          if (mid <= lo || mid >= hi) break;
          const real am = clenshaw(pt.a, mid) - q;
          if ((am <= 0) == (aL <= 0)) lo = mid; else hi = mid;
        }
        t = 0.5 * (lo + hi);
      } else {
        const bool left = std::abs(aL) < std::abs(aR);
        t = left ? -1.0 : 1.0;
        const real wend = clenshaw(pt.w, t);
        over = wend > 0 ? std::abs(left ? aL : aR) / wend : std::numeric_limits<real>::infinity();
      }
      ec = pt.u0 + pt.hu * t;
    }
    if (over < best_over) {
      best_over = over;
      best_e = ec;
    }
  }
  return best_e;
}

inline inverse_result entropy_eos::solve_energy(real rho, real p_target, real e_hint) const {
  constexpr real eps = std::numeric_limits<real>::epsilon();
  inverse_result res;
  if (!(rho > 0.0) || !std::isfinite(rho) || !std::isfinite(p_target)) return res;
  const real ec = center_energy(rho);
  real e = std::isfinite(e_hint) ? e_hint : ec;
  if (!std::isfinite(e)) return res;
  // Information from the continuation outside the table is not trusted while the band centre
  // at this density lies in the table: such iterates are pulled back to the last in-table one.
  bool trust_ext = true;
  real e_in = std::numeric_limits<real>::quiet_NaN();
  if (std::isfinite(ec) && thermo<real>(tb_, rho, ec).status == eval_status::in_table) {
    trust_ext = false;
    e_in = ec;
  }
  int pulls = 0;
  const real scale0 = std::max(std::abs(e), real(1));
  real lo = -std::numeric_limits<real>::infinity(), hi = std::numeric_limits<real>::infinity();
  bool have_lo = false, have_hi = false;
  real best_f = std::numeric_limits<real>::infinity(), best_e = e;
  eval_status best_status = eval_status::invalid;
  int stall = 0;
  real last_step = 0.01 * scale0;  // search step when no usable derivative exists
  constexpr int max_it = 300;
  for (int it = 1; it <= max_it; ++it) {
    res.iterations = it;
    const auto st = thermo<real>(tb_, rho, e);
    const bool in_tab = st.status == eval_status::in_table;
    if (!trust_ext && !in_tab) {
      if (pulls++ < 60 && std::isfinite(e_in) && 0.5 * (e + e_in) != e) {
        e = 0.5 * (e + e_in);
        continue;
      }
      // the solution lies outside the table: continue with the extension, bracket reset
      trust_ext = true;
      have_lo = have_hi = res.bracketed = false;
      best_f = std::numeric_limits<real>::infinity();
      stall = 0;
    }
    const bool ok = st.status != eval_status::invalid && std::isfinite(st.p) && std::isfinite(st.p_e);
    if (in_tab) e_in = e;
    real step = std::numeric_limits<real>::quiet_NaN();
    if (ok) {
      const real f = st.p - p_target;
      if (std::abs(f) < best_f) {
        best_f = std::abs(f);
        best_e = e;
        best_status = st.status;
        res.residual = f;
        stall = 0;
      } else {
        ++stall;
      }
      if (f == 0.0) {
        res.converged = true;
        break;
      }
      if (f < 0) { lo = e; have_lo = true; } else { hi = e; have_hi = true; }
      res.bracketed = have_lo && have_hi;
      if (st.p_e > 0.0) step = -f / st.p_e;
      if (std::isfinite(step) && std::abs(step) <= 8 * eps * std::max(std::abs(e), scale0 * eps)) {
        best_e = e;
        best_status = st.status;
        res.residual = f;
        res.converged = true;
        break;
      }
      if (res.bracketed && stall >= 3) {  // noise floor with the root bracketed
        res.converged = true;
        break;
      }
    }
    real e_next;
    if (res.bracketed) {
      if (hi - lo <= 8 * eps * std::max(std::abs(lo), std::abs(hi))) {
        res.converged = true;
        break;
      }
      e_next = std::isfinite(step) ? e + step : 0.5 * (lo + hi);
      if (!(e_next > lo && e_next < hi)) e_next = 0.5 * (lo + hi);
    } else if (ok && std::isfinite(step)) {
      e_next = e + step;
      last_step = std::abs(step);
    } else if (ok) {
      // no usable derivative: move in the direction that increases p if p < p*, doubling
      last_step *= 2;
      e_next = e + (st.p < p_target ? last_step : -last_step);
    } else {
      // invalid state: retreat towards the last in-table (or bracket) point
      last_step *= 0.5;
      const real anchor = std::isfinite(e_in) ? e_in : (have_lo ? lo : (have_hi ? hi : e - last_step));
      e_next = 0.5 * (e + anchor);
    }
    if (!(e_next != e)) {
      res.converged = res.bracketed;
      break;
    }
    e = e_next;
  }
  res.e = best_e;
  res.status = best_status;
  if (res.status == eval_status::invalid) res.converged = false;
  return res;
}

}  // namespace stdg::eos::surrogate_a

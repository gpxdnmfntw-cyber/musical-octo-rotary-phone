#pragma once
// Adapters of the candidate (B) EOS to the L1-A EOS concept stdg::euler::Eos
// (stdg/euler/eos.hpp): p(rho, e) with first and second partials and the evaluation
// status, and the inverse e(rho, p). WP L2-C (issue #54).
//
//   euler_eos       stateless (option (i) with the start value from the table geometry):
//                   one call per state is a function of (rho, e), as the kernels assume.
//   euler_eos_warm  one object per evaluation point; it keeps the last temperature found at
//                   that point and starts the next inner solve from it. This is the
//                   warm-start variant the benchmark protocol measures (docs/eos/
//                   benchmark-protocol.md Sect. 3.6): its results depend on the history at
//                   round-off level (docs/eos/surrogate-b.md Sect. 3) and the object is not
//                   safe for concurrent calls.
//
// Both declare `warm_start_bytes_per_point` and provide temperature(rho, e) for the harness.

#include <cstddef>

#include "stdg/eos/surrogate_b/eos.hpp"
#include "stdg/euler/eos.hpp"

namespace stdg::eos::surrogate_b {

namespace detail {

[[nodiscard]] inline euler::eos_point to_eos_point(const state<real>& s) noexcept {
  euler::eos_point q{};
  q.p = s.p;
  q.p_rho = s.p_rho;
  q.p_e = s.p_e;
  q.p_rhorho = s.p_rhorho;
  q.p_rhoe = s.p_rhoe;
  q.p_ee = s.p_ee;
  q.status = s.st == status::in_table   ? euler::eos_status::in_table
             : s.st == status::extended ? euler::eos_status::extended
                                        : euler::eos_status::invalid;
  return q;
}

}  // namespace detail

struct euler_eos {
  static constexpr std::size_t warm_start_bytes_per_point = 0;
  const helmholtz_eos* eos = nullptr;

  [[nodiscard]] euler::eos_point pressure(real rho, real e) const noexcept {
    return detail::to_eos_point(eos->eval(rho, e));
  }
  [[nodiscard]] real internal_energy(real rho, real p) const noexcept { return eos->internal_energy(rho, p); }
  [[nodiscard]] real temperature(real rho, real e) const noexcept { return eos->temperature(rho, e).T; }
};

struct euler_eos_warm {
  static constexpr std::size_t warm_start_bytes_per_point = sizeof(real);
  const helmholtz_eos* eos = nullptr;
  mutable real T_last = nan_v;  ///< temperature of the last valid evaluation at this point

  [[nodiscard]] euler::eos_point pressure(real rho, real e) const noexcept {
    // A NaN start value cannot be evaluated: the solve then uses the stateless start.
    const state<real> s = eos->eval(rho, e, T_last);
    if (s.st != status::invalid) T_last = s.T;
    return detail::to_eos_point(s);
  }
  [[nodiscard]] real internal_energy(real rho, real p) const noexcept { return eos->internal_energy(rho, p); }
  [[nodiscard]] real temperature(real rho, real e) const noexcept {
    const temperature_result t = eos->temperature(rho, e, T_last);
    if (t.st != status::invalid) T_last = t.T;
    return t.T;
  }
};

static_assert(euler::Eos<euler_eos>);
static_assert(euler::Eos<euler_eos_warm>);

}  // namespace stdg::eos::surrogate_b

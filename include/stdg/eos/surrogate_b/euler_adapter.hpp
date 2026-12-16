#pragma once
// Adapters of the candidate (B) EOS to the L1-A EOS concept stdg::euler::Eos
// (stdg/euler/eos.hpp): p(rho, e) with first and second partials and the evaluation
// status, and the inverse e(rho, p). WP L2-C (issue #54).
//
//   euler_eos       stateless (option (i) with the start value from the table geometry):
//                   one call per state is a function of (rho, e), as the kernels assume.
//                   This is the adapter for the residual and the KINSOL path.
//   euler_eos_warm  one object per evaluation point; the inner solve starts from the
//                   temperature of the last *committed* state at that point. pressure() and
//                   temperature() never change the object: the caller calls commit() once
//                   a state is accepted (KINSOL: after an accepted step, never for a
//                   line-search trial or a difference-quotient Jv evaluation). So F(u) at a
//                   given u does not depend on which trials were evaluated before. Where
//                   T(rho, e) is unique the warm result differs from the stateless one by
//                   round-off (docs/eos/surrogate-b.md Sect. 3); where it is not, both are
//                   invalid. This is the variant the benchmark protocol measures
//                   (docs/eos/benchmark-protocol.md Sect. 3.6). commit() is not safe for
//                   concurrent calls on the same object.
//
// Both declare `warm_start_bytes_per_point` and provide temperature(rho, e) for the harness.
// Both reference a helmholtz_eos that must outlive them; there is no default (null) state.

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
  q.status = s.st;  // one status type (ADR 0019)
  return q;
}

}  // namespace detail

struct euler_eos {
  static constexpr std::size_t warm_start_bytes_per_point = 0;

  explicit euler_eos(const helmholtz_eos& eos) noexcept : eos_(&eos) {}
  explicit euler_eos(const helmholtz_eos&& eos) = delete;

  [[nodiscard]] euler::eos_point pressure(real rho, real e) const noexcept {
    return detail::to_eos_point(eos_->eval(rho, e));
  }
  [[nodiscard]] real internal_energy(real rho, real p) const { return eos_->internal_energy(rho, p); }
  [[nodiscard]] real temperature(real rho, real e) const noexcept { return eos_->temperature(rho, e).T; }

private:
  const helmholtz_eos* eos_;
};

struct euler_eos_warm {
  static constexpr std::size_t warm_start_bytes_per_point = sizeof(real);

  explicit euler_eos_warm(const helmholtz_eos& eos) noexcept : eos_(&eos) {}
  explicit euler_eos_warm(const helmholtz_eos&& eos) = delete;

  /// p(rho, e) warm-started from the committed temperature (NaN before the first commit:
  /// the solve then uses the stateless start). Does not change the object.
  [[nodiscard]] euler::eos_point pressure(real rho, real e) const noexcept {
    return detail::to_eos_point(eos_->eval(rho, e, T_start_));
  }
  [[nodiscard]] real internal_energy(real rho, real p) const { return eos_->internal_energy(rho, p); }
  /// T(rho, e) warm-started from the committed temperature. Does not change the object.
  [[nodiscard]] real temperature(real rho, real e) const noexcept { return eos_->temperature(rho, e, T_start_).T; }

  /// Commit hook: the state (rho, e) at this point has been accepted. Its temperature
  /// becomes the start value of later evaluations. An invalid state leaves the start
  /// value unchanged. Returns whether a temperature was stored.
  bool commit(real rho, real e) noexcept {
    const temperature_result t = eos_->temperature(rho, e, T_start_);
    if (t.st == status::invalid) return false;
    T_start_ = t.T;
    return true;
  }
  /// Commit hook for a caller that already holds the temperature of the accepted state
  /// (e.g. state<real>::T of the accepted evaluation).
  void commit_temperature(real T) noexcept { T_start_ = T; }

  /// The start value: temperature of the last committed state (NaN before the first).
  [[nodiscard]] real committed_temperature() const noexcept { return T_start_; }

private:
  const helmholtz_eos* eos_;
  real T_start_ = nan_v;
};

static_assert(euler::Eos<euler_eos>);
static_assert(euler::Eos<euler_eos_warm>);

}  // namespace stdg::eos::surrogate_b

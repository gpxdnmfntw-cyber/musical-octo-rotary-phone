#pragma once
// Adapter of the candidate-(A) water/steam surrogate s(rho, e) (stdg::eos::surrogate_a,
// WP L2-B) to the phase EOS concept of stdg::bn. Owner: WP-BN (issue #80).
//
// The surrogate gives the full thermodynamic state from the third-order jet of s(rho, e);
// this adapter only selects p with its partials, T with its first partials and s, and maps
// the evaluation status. `gas_constant` is the specific gas constant used for the mole
// fractions of the gas phases (steam: specific gas constant of water of IAPWS-IF97,
// R = 0.461526 kJ/(kg K)); pass 0 for the liquid table.

#include "stdg/bn/eos.hpp"
#include "stdg/eos/surrogate_a/eos.hpp"

namespace stdg::bn {

/// Specific gas constant of ordinary water substance in IAPWS-IF97, J/(kg K).
inline constexpr real gas_constant_water = 461.526;

class surrogate_phase {
public:
  explicit surrogate_phase(eos::surrogate_a::table_view tb, real gas_constant = 0) : eos_(tb), R_(gas_constant) {}

  [[nodiscard]] const eos::surrogate_a::entropy_eos& base() const noexcept { return eos_; }

  [[nodiscard]] eos_point pressure(real rho, real e) const {
    const auto s = eos_.template state<real>(rho, e);
    return {s.p, s.p_rho, s.p_e, s.p_rhorho, s.p_rhoe, s.p_ee, map(s.status)};
  }
  [[nodiscard]] real internal_energy(real rho, real p) const { return eos_.internal_energy(rho, p); }
  [[nodiscard]] caloric_point caloric(real rho, real e) const {
    const auto s = eos_.template state<real>(rho, e);
    return {s.temperature, s.T_rho, s.T_e, s.s, map(s.status)};
  }
  [[nodiscard]] real gas_constant() const noexcept { return R_; }

  template <class X>
  [[nodiscard]] generic_point<X> generic(const X& rho, const X& e) const {
    const auto s = eos_.template state<X>(rho, e);
    return {s.p, s.p_rho, s.p_e, s.temperature, s.s};
  }

private:
  [[nodiscard]] static constexpr eos_status map(eos::surrogate_a::eval_status st) noexcept {
    using S = eos::surrogate_a::eval_status;
    return st == S::in_table ? eos_status::in_table : st == S::extended ? eos_status::extended : eos_status::invalid;
  }
  eos::surrogate_a::entropy_eos eos_;
  real R_;
};

static_assert(PhaseEos<surrogate_phase> && GasEos<surrogate_phase>);

}  // namespace stdg::bn

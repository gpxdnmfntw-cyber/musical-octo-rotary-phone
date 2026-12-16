#pragma once
// Viscosity of water in the EOS variables (rho, e) of the Euler kernels: the Chebyshev
// surrogate mu(rho, T) composed with the temperature T(rho, e) of a thermodynamic EOS.
// Owner: WP-FRIC (#85). Include only where stdg/euler/friction.hpp exists.
//
//   mu(rho, e) = mu_s(rho, T(rho, e)),
//   mu_rho = d_rho mu_s + d_T mu_s T_rho,   mu_e = d_T mu_s T_e.
//
// The thermodynamic EOS must provide state(rho, e) with members status (in_table / extended /
// invalid), temperature, T_rho, T_e (candidate (A): stdg::eos::surrogate_a::entropy_eos).
// Status: invalid if the EOS is invalid or T <= 0; extended if the EOS is extended or the
// point is outside the surrogate's box; in_table otherwise.

#include <cmath>
#include <utility>

#include "stdg/eos/transport/surrogate.hpp"
#include "stdg/euler/friction.hpp"

namespace stdg::eos::transport {

template <class ThermoEos>
class water_viscosity_of_state {
public:
  explicit water_viscosity_of_state(const ThermoEos& eos, log_surrogate mu = water_viscosity())
      : eos_(&eos), mu_(std::move(mu)) {}

  [[nodiscard]] euler::viscosity_point viscosity(real rho, real e) const {
    using euler::eos_status;
    euler::viscosity_point v;
    const auto s = eos_->template state<real>(rho, e);
    const auto st = static_cast<int>(s.status);  // in_table = 0, extended = 1, invalid = 2
    if (st >= 2 || !(s.temperature > 0) || !std::isfinite(s.temperature)) {
      v.status = eos_status::invalid;
      return v;
    }
    const property_point p = mu_(rho, s.temperature);
    v.mu = p.value;
    v.mu_rho = p.d_rho + p.d_T * s.T_rho;
    v.mu_e = p.d_T * s.T_e;
    v.status = (st == 1 || p.status == range_status::extrapolated) ? eos_status::extended : eos_status::in_table;
    return v;
  }

  [[nodiscard]] const log_surrogate& surrogate() const noexcept { return mu_; }

private:
  const ThermoEos* eos_;
  log_surrogate mu_;
};

}  // namespace stdg::eos::transport

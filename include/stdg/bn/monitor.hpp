#pragma once
// Indicators of the n-phase Baer-Nunziato state. Owner: WP-BN (issue #80).
//
// PLAN.md D16: conditioning and positivity indicators are reported, not used to reject; only
// exactly invalid states (to_primitive: status invalid) are rejected. The quantities below
// are the monitors T2 asks for (Remark 5.7(2), Prop. 3.7, Remark 7.4).

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>

#include "stdg/bn/source.hpp"
#include "stdg/bn/state.hpp"
#include "stdg/core.hpp"

namespace stdg::bn {

struct monitor {
  real alpha_min = std::numeric_limits<real>::infinity();  ///< smallest volume fraction
  /// min_k | |u_k - u_I| - c_k | / c_k over the gas phases: distance to the resonance (R1).
  real interface_resonance = std::numeric_limits<real>::infinity();
  /// min_k | |u_k| - c_k | / c_k: distance to the sonic resonance (R2) of the stationary field.
  real sonic_resonance = std::numeric_limits<real>::infinity();
  /// max gas-gas slip |u_j - u_i| / min gas sound speed (hyperbolicity with Dalton forces
  /// was found for values below about 2, T2 Prop. 3.7); 0 for n <= 2.
  real gas_slip = 0;
  /// max over gas pairs of |p_j - p_i| / max(p_j, p_i); 0 for n <= 2.
  real gas_pressure_imbalance = 0;
  /// With the relaxation input (monitors(w, rel)): the declared alpha_min (D19), the number
  /// of phases with alpha_k < alpha_min (one of the three D19 indicators), and whether the
  /// trace-liquid lock is switched off by the input option (n >= 3, D27).
  real declared_alpha_min = 0;
  int phases_below_alpha_min = 0;
  bool lock_off = false;
};

template <std::size_t n>
[[nodiscard]] monitor monitors(const state<real, n>& w) {
  monitor mo{};
  real cg_min = std::numeric_limits<real>::infinity();
  for (std::size_t k = 0; k < n; ++k) {
    const real c = std::sqrt(w.ph[k].c2);
    mo.alpha_min = std::min(mo.alpha_min, w.ph[k].alpha);
    mo.sonic_resonance = std::min(mo.sonic_resonance, std::abs(std::abs(w.ph[k].u) - c) / c);
    if (k >= 1) {
      mo.interface_resonance =
          std::min(mo.interface_resonance, std::abs(std::abs(w.ph[k].u - w.ph[0].u) - c) / c);
      cg_min = std::min(cg_min, c);
    }
  }
  for (std::size_t j = 1; j < n; ++j)
    for (std::size_t i = j + 1; i < n; ++i) {
      mo.gas_slip = std::max(mo.gas_slip, std::abs(w.ph[j].u - w.ph[i].u) / cg_min);
      mo.gas_pressure_imbalance = std::max(
          mo.gas_pressure_imbalance, std::abs(w.ph[j].p - w.ph[i].p) / std::max(w.ph[j].p, w.ph[i].p));
    }
  return mo;
}

/// monitors(w) plus the indicators that need the relaxation input.
template <std::size_t n>
[[nodiscard]] monitor monitors(const state<real, n>& w, const relaxation<n>& rel) {
  monitor mo = monitors(w);
  mo.declared_alpha_min = rel.alpha_min;
  for (std::size_t k = 0; k < n; ++k)
    if (w.ph[k].alpha < rel.alpha_min) ++mo.phases_below_alpha_min;
  mo.lock_off = n >= 3 && rel.lock_off;
  return mo;
}

}  // namespace stdg::bn

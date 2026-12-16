#pragma once
// Hydrostatic rest state that is exactly representable by a Chebyshev polynomial (WP L1-V).
//
// Straight inclined pipe (constant g_t = g . t), rest state u = 0 with density
//   rho(s) = sum_n r_n T_n(z), z = 2 s/L - 1  (degree <= N, caller supplies r_n),
// and pressure p(s) = p_ref + g_t int_0^s rho ds' (exact Chebyshev antiderivative), so that
// dp/ds = rho g_t. For any area A(s) this is an exact steady state of quasi-1D Euler, and
// lies in P_N whenever deg rho + 1 <= N, so a well-balanced scheme must preserve it to
// round-off (gate G4a). The energy equation is trivially satisfied at rest.

#include <array>
#include <cstddef>
#include <span>

#include "stdg/cheb/runtime.hpp"
#include "stdg/core.hpp"
#include "stdg/verify/eos.hpp"

namespace stdg::verify {

template <std::size_t K>  // number of density coefficients, degree K-1
struct PolynomialRest {
  real L = 1, g_t = -1.0, p_ref = 1e5;
  std::array<real, K> rho_coeffs{};  ///< Chebyshev coefficients of rho in z = 2 s/L - 1

  [[nodiscard]] real rho(real s) const noexcept {
    return cheb::eval(std::span<const real>(rho_coeffs), 2 * s / L - 1);
  }
  /// Pressure by exact antiderivative: p(s) = p_ref + g_t (L/2) int_{-1}^{z} rho dz.
  [[nodiscard]] real p(real s) const {
    std::array<real, K + 1> F{};
    cheb::antiderivative(std::span<const real>(rho_coeffs), std::span<real>(F));
    return p_ref + g_t * 0.5 * L * cheb::eval(std::span<const real>(F), 2 * s / L - 1);
  }
  [[nodiscard]] Primitive state(real s) const { return {rho(s), 0, p(s)}; }
};

}  // namespace stdg::verify

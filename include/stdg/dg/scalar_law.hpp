#pragma once
// Scalar conservation laws u_t + f(u)_x = 0 for the L0 space-time DG slab. Owner: WP L0-D.
//
// A ScalarLaw provides the pointwise flux and its derivative, the wave-speed bound used by
// the Rusanov fluctuation and its derivative (for exact Jacobians), and the polynomial
// degree of the flux in u (`flux_degree`, 0 = not polynomial). For flux_degree = p >= 1 the
// slab forms f(u) exactly in P_{pN} (issue #29, item 3); otherwise only CGL interpolation
// is admissible (item 4). Laws with an exact Riemann solver may also provide `godunov`.

#include <cmath>
#include <concepts>
#include <cstddef>

#include "stdg/core.hpp"

namespace stdg::dg {

/// Value and partial derivatives of a two-point numerical flux G(uL, uR).
struct FluxValue {
  real g = 0;
  real dg_duL = 0;
  real dg_duR = 0;
};

template <class L>
concept ScalarLaw = requires(const L& law, real u) {
  { L::flux_degree } -> std::convertible_to<std::size_t>;
  { law.flux(u) } -> std::convertible_to<real>;
  { law.flux_derivative(u) } -> std::convertible_to<real>;
  { law.max_speed(u) } -> std::convertible_to<real>;             // >= |f'(u)|
  { law.max_speed_derivative(u) } -> std::convertible_to<real>;  // d max_speed / du
};

template <class L>
concept ScalarLawWithGodunov = ScalarLaw<L> && requires(const L& law, real a, real b) {
  { law.godunov(a, b) } -> std::convertible_to<FluxValue>;
};

/// Linear advection f(u) = a u.
struct LinearAdvection {
  static constexpr std::size_t flux_degree = 1;
  real a = 1.0;

  [[nodiscard]] real flux(real u) const noexcept { return a * u; }
  [[nodiscard]] real flux_derivative(real /*u*/) const noexcept { return a; }
  [[nodiscard]] real max_speed(real /*u*/) const noexcept { return std::abs(a); }
  [[nodiscard]] real max_speed_derivative(real /*u*/) const noexcept { return 0; }
  /// Exact Riemann flux = upwind flux.
  [[nodiscard]] FluxValue godunov(real uL, real uR) const noexcept {
    return a >= 0 ? FluxValue{a * uL, a, 0} : FluxValue{a * uR, 0, a};
  }
};

/// Inviscid Burgers f(u) = u^2 / 2.
struct Burgers {
  static constexpr std::size_t flux_degree = 2;

  [[nodiscard]] real flux(real u) const noexcept { return 0.5 * u * u; }
  [[nodiscard]] real flux_derivative(real u) const noexcept { return u; }
  [[nodiscard]] real max_speed(real u) const noexcept { return std::abs(u); }
  [[nodiscard]] real max_speed_derivative(real u) const noexcept {
    return u > 0 ? 1.0 : (u < 0 ? -1.0 : 0.0);
  }
  /// Exact Riemann (Godunov) flux for the convex flux u^2/2 (e.g. R.J. LeVeque, "Finite
  /// Volume Methods for Hyperbolic Problems", CUP 2002, Sect. 12.2):
  ///   uL <= uR: min over [uL, uR] of f;  uL > uR: max(f(uL), f(uR)).
  [[nodiscard]] FluxValue godunov(real uL, real uR) const noexcept {
    if (uL <= uR) {
      if (uL > 0) return {flux(uL), uL, 0};
      if (uR < 0) return {flux(uR), 0, uR};
      return {0, 0, 0};
    }
    return (uL + uR > 0) ? FluxValue{flux(uL), uL, 0} : FluxValue{flux(uR), 0, uR};
  }
};

static_assert(ScalarLawWithGodunov<LinearAdvection>);
static_assert(ScalarLawWithGodunov<Burgers>);

}  // namespace stdg::dg

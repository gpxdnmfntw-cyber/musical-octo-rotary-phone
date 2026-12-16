#pragma once
// Element-level operators for the space-time Chebyshev DG slab. Owner: WP L0-D.
//
// Conventions (issue #4, PLAN.md D3):
//   * one space-time element carries the Chebyshev coefficients U[b * (N+1) + a] of
//     T_a(xi) T_b(tau), i.e. a 2D coefficient array with extents (N+1 [xi], N+1 [tau]),
//     axis 0 (xi) fastest, as in stdg::cheb::apply_axis;
//   * all integrals are unweighted over [-1,1]; "projection" means the unweighted L^2
//     projection Pi_N in Chebyshev coefficient space, stdg::cheb::l2_projection_matrix
//     (no local conversion, no quadrature);
//   * "padded" values of a degree-N series are its values at the M+1 CGL nodes of a finer
//     grid; a polynomial of degree <= M is recovered exactly from them by the DCT-I of
//     size M (stdg::cheb::values_to_coeffs_matrix<M>). This is how exact products of
//     polynomial fluxes are formed: f(u) for a degree-p polynomial f and u in P_N lies in
//     P_{pN}, so f(values on M = pN grid) -> DCT gives the exact coefficients.

#include <array>
#include <cstddef>
#include <span>

#include "stdg/cheb/cheb.hpp"
#include "stdg/cheb/projection.hpp"
#include "stdg/core.hpp"

namespace stdg::dg {

using cheb::matrix;

namespace detail {

/// TODO(#34): the padded values matrix belongs to stdg::cheb (typed coefficient/nodal
/// separation); it is kept here until #34 provides it.
/// Padded Vandermonde matrix V(k, n) = T_n(x_k^M), x_k^M = cos(pi k / M), k = 0..M, n = 0..N.
template <std::size_t N, std::size_t M>
matrix<M + 1, N + 1> make_padded_vandermonde() {
  matrix<M + 1, N + 1> V{};
  for (std::size_t k = 0; k <= M; ++k)
    for (std::size_t n = 0; n <= N; ++n) V(k, n) = cheb::detail::cos_pi_frac<M>(n * k);
  return V;
}

}  // namespace detail

/// Unweighted L^2 projection P_M -> P_N in Chebyshev coefficients ((N+1) x (M+1)).
template <std::size_t M, std::size_t N>
[[nodiscard]] constexpr const matrix<N + 1, M + 1>& l2_projection_matrix() noexcept {
  return cheb::l2_projection_matrix<N, M + 1>();
}

/// Values at the M+1 CGL nodes of a degree-N series ((M+1) x (N+1); M = N gives the
/// usual coefficients -> values matrix).
template <std::size_t N, std::size_t M>
[[nodiscard]] const matrix<M + 1, N + 1>& padded_vandermonde() {
  static const matrix<M + 1, N + 1> V = detail::make_padded_vandermonde<N, M>();
  return V;
}

/// 2D coefficient array of one scalar field on a space-time element.
template <std::size_t N>
using element_coeffs = std::array<real, (N + 1) * (N + 1)>;

/// 1D coefficient series of degree N (traces).
template <std::size_t N>
using series = std::array<real, N + 1>;

/// Trace at xi = +1 (side > 0) or xi = -1 (side < 0): a series in tau.
template <std::size_t N>
[[nodiscard]] constexpr series<N> xi_trace(std::span<const real> U, int side) noexcept {
  series<N> t{};
  for (std::size_t b = 0; b <= N; ++b) {
    real s = 0;
    for (std::size_t a = 0; a <= N; ++a) {
      const real c = U[b * (N + 1) + a];
      s += (side < 0 && a % 2 == 1) ? -c : c;
    }
    t[b] = s;
  }
  return t;
}

/// Trace at tau = +1 (slab end): a series in xi.
template <std::size_t N>
[[nodiscard]] constexpr series<N> tau_end_trace(std::span<const real> U) noexcept {
  series<N> t{};
  for (std::size_t b = 0; b <= N; ++b)
    for (std::size_t a = 0; a <= N; ++a) t[a] += U[b * (N + 1) + a];
  return t;
}

/// Integral over [-1,1]^2 of the 2D series U (exact).
template <std::size_t N>
[[nodiscard]] constexpr real element_integral(std::span<const real> U) noexcept {
  constexpr auto w = cheb::integral_weights<N + 1>();
  real s = 0;
  for (std::size_t b = 0; b <= N; b += 2)
    for (std::size_t a = 0; a <= N; a += 2) s += w[a] * w[b] * U[b * (N + 1) + a];
  return s;
}

}  // namespace stdg::dg

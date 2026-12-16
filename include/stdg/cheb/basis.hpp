#pragma once
// Chebyshev basis on [-1,1]: Chebyshev-Gauss-Lobatto (CGL) nodes, the DCT-I
// transforms between nodal values and coefficients, Clenshaw evaluation and traces.
// Owner: WP L0-A.
//
// Conventions (PLAN.md D3, issue #1):
//   * degree N is a compile-time std::size_t, N >= 1;
//   * coefficients c[0..N] multiply T_0..T_N;
//   * CGL nodes xi_k = cos(pi k / N), k = 0..N, in descending order (xi_0 = +1).
//
// References: J.C. Mason & D.C. Handscomb, "Chebyshev Polynomials", Chapman & Hall/CRC
// (2003), Sect. 2.4 (Clenshaw recurrence) and Sect. 6.3 (discrete orthogonality on the
// Gauss-Lobatto points); L.N. Trefethen, "Approximation Theory and Approximation
// Practice", SIAM (2013), Ch. 2-3.

#include <array>
#include <cmath>
#include <cstddef>
#include <numbers>

#include "stdg/cheb/matrix.hpp"
#include "stdg/core.hpp"

namespace stdg::cheb {

template <std::size_t N>
using coeffs = std::array<real, N + 1>;

namespace detail {

template <std::size_t N>
std::array<real, N + 1> make_cgl_nodes() {
  static_assert(N >= 1, "Chebyshev degree must be >= 1");
  // xi_k = cos(pi k/N) = sin(pi (N - 2k) / (2N)). The sine form is evaluated at
  // arguments symmetric about 0, so the computed nodes are exactly antisymmetric
  // (xi_{N-k} == -xi_k) and the midpoint (N even) is exactly 0.
  std::array<real, N + 1> x{};
  const long double h = std::numbers::pi_v<long double> / (2.0L * static_cast<long double>(N));
  for (std::size_t k = 0; k <= N; ++k) {
    const long double m = static_cast<long double>(N) - 2.0L * static_cast<long double>(k);
    x[k] = static_cast<real>(std::sin(m * h));
  }
  return x;
}

}  // namespace detail

/// CGL nodes xi_k = cos(pi k/N), k = 0..N (descending, xi_0 = 1, xi_N = -1).
template <std::size_t N>
[[nodiscard]] const std::array<real, N + 1>& cgl_nodes() {
  static const std::array<real, N + 1> x = detail::make_cgl_nodes<N>();
  return x;
}

namespace detail {

/// cos(pi m / N) for any integer m >= 0, read from the node table after exact reduction.
template <std::size_t N>
real cos_pi_frac(std::size_t m) {
  const auto& x = cgl_nodes<N>();
  m %= 2 * N;
  return m <= N ? x[m] : x[2 * N - m];
}

template <std::size_t N>
matrix<N + 1, N + 1> make_coeffs_to_values() {
  matrix<N + 1, N + 1> V{};
  for (std::size_t k = 0; k <= N; ++k)
    for (std::size_t n = 0; n <= N; ++n) V(k, n) = cos_pi_frac<N>(n * k);  // T_n(xi_k)
  return V;
}

template <std::size_t N>
matrix<N + 1, N + 1> make_values_to_coeffs() {
  // Discrete orthogonality on CGL points (Mason & Handscomb Sect. 6.3):
  //   sum''_k T_m(xi_k) T_n(xi_k) = (N/2) delta_mn  (0 < n < N),  N delta_mn (n = 0, N),
  // where '' halves the k = 0 and k = N terms. Hence
  //   c_n = (2 / (N gamma_n)) sum''_k f_k T_n(xi_k),  gamma_0 = gamma_N = 2, else 1.
  matrix<N + 1, N + 1> F{};
  const real Nr = static_cast<real>(N);
  for (std::size_t n = 0; n <= N; ++n) {
    const real gn = (n == 0 || n == N) ? 2.0 : 1.0;
    for (std::size_t k = 0; k <= N; ++k) {
      const real wk = (k == 0 || k == N) ? 0.5 : 1.0;
      F(n, k) = 2.0 * wk / (Nr * gn) * cos_pi_frac<N>(n * k);
    }
  }
  return F;
}

}  // namespace detail

/// Matrix V with V(k,n) = T_n(xi_k): nodal values = V * coefficients.
template <std::size_t N>
[[nodiscard]] const matrix<N + 1, N + 1>& coeffs_to_values_matrix() {
  static const matrix<N + 1, N + 1> V = detail::make_coeffs_to_values<N>();
  return V;
}

/// Inverse of coeffs_to_values_matrix (DCT-I): coefficients of the CGL interpolant.
template <std::size_t N>
[[nodiscard]] const matrix<N + 1, N + 1>& values_to_coeffs_matrix() {
  static const matrix<N + 1, N + 1> F = detail::make_values_to_coeffs<N>();
  return F;
}

/// Coefficients of the degree-N interpolant of the nodal values f(xi_k).
template <std::size_t N>
[[nodiscard]] coeffs<N> values_to_coeffs(const std::array<real, N + 1>& f) {
  return matvec(values_to_coeffs_matrix<N>(), f);
}

/// Nodal values at the CGL points of the series with coefficients c.
template <std::size_t N>
[[nodiscard]] std::array<real, N + 1> coeffs_to_values(const coeffs<N>& c) {
  return matvec(coeffs_to_values_matrix<N>(), c);
}

/// Chebyshev series sum_n c_n T_n(x) by the Clenshaw recurrence
/// (Mason & Handscomb Sect. 2.4.1). Valid for any x; works for any array length.
template <std::size_t M>
[[nodiscard]] constexpr real eval(const std::array<real, M>& c, real x) noexcept {
  static_assert(M >= 1);
  real b1 = 0, b2 = 0;
  const real two_x = 2 * x;
  for (std::size_t n = M - 1; n >= 1; --n) {
    const real b0 = c[n] + two_x * b1 - b2;
    b2 = b1;
    b1 = b0;
  }
  return c[0] + x * b1 - b2;
}

/// Trace at xi = +1: sum_n c_n (T_n(1) = 1).
template <std::size_t M>
[[nodiscard]] constexpr real trace_plus(const std::array<real, M>& c) noexcept {
  real s = 0;
  for (std::size_t n = 0; n < M; ++n) s += c[n];
  return s;
}

/// Trace at xi = -1: sum_n (-1)^n c_n (T_n(-1) = (-1)^n).
template <std::size_t M>
[[nodiscard]] constexpr real trace_minus(const std::array<real, M>& c) noexcept {
  real s = 0;
  for (std::size_t n = 0; n < M; ++n) s += (n % 2 == 0) ? c[n] : -c[n];
  return s;
}

/// Row vector e with e . c = trace at +1 (sign = +1) or -1 (sign = -1).
template <std::size_t N>
[[nodiscard]] constexpr coeffs<N> trace_functional(int sign) noexcept {
  coeffs<N> e{};
  for (std::size_t n = 0; n <= N; ++n) e[n] = (sign < 0 && n % 2 == 1) ? -1.0 : 1.0;
  return e;
}

}  // namespace stdg::cheb

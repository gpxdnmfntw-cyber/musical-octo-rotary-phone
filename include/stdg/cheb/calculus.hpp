#pragma once
// Differentiation, integration and antiderivatives of Chebyshev series. Owner: WP L0-A.
//
// Formulas: T_n' = 2n (T_{n-1} + T_{n-3} + ...) (halving the T_0 term), equivalently the
// backward recurrence d_{n-1} = d_{n+1} + 2n c_n; int T_n = T_{n+1}/(2(n+1)) -
// T_{n-1}/(2(n-1)) (n >= 2), int T_0 = T_1, int T_1 = T_2/4; int_{-1}^{1} T_n = 2/(1-n^2)
// for even n and 0 for odd n. See Mason & Handscomb, "Chebyshev Polynomials" (2003),
// Sect. 2.4.4-2.4.5.

#include <array>
#include <cstddef>

#include "stdg/cheb/basis.hpp"
#include "stdg/cheb/matrix.hpp"
#include "stdg/core.hpp"

namespace stdg::cheb {

/// Coefficients of d/dxi of the series c (same length; the top coefficient is 0).
template <std::size_t M>
[[nodiscard]] constexpr std::array<real, M> derivative(const std::array<real, M>& c) noexcept {
  std::array<real, M> d{};
  if constexpr (M >= 2) {
    // d_{n-1} = d_{n+1} + 2 n c_n, n = M-1, ..., 1, with d_{M-1} = d_M = 0.
    real dp1 = 0;  // d_{n+1}
    real dn = 0;   // d_n
    for (std::size_t n = M - 1; n >= 1; --n) {
      const real dm1 = dp1 + 2 * static_cast<real>(n) * c[n];
      d[n - 1] = dm1;
      dp1 = dn;
      dn = dm1;
    }
    d[0] *= 0.5;
  }
  return d;
}

namespace detail {

/// Matrix of derivative on P_N (column n = coefficients of T_n').
template <std::size_t N>
[[nodiscard]] constexpr matrix<N + 1, N + 1> make_derivative_matrix() noexcept {
  static_assert(N >= 1, "Chebyshev degree must be >= 1");
  matrix<N + 1, N + 1> D{};
  for (std::size_t n = 0; n <= N; ++n) {
    coeffs<N> e{};
    e[n] = 1;
    const coeffs<N> d = derivative(e);
    for (std::size_t m = 0; m <= N; ++m) D(m, n) = d[m];
  }
  return D;
}

}  // namespace detail

/// Deprecated: builder moved to detail; use derivative_matrix<N>() (static table).
template <std::size_t N>
[[deprecated("use stdg::cheb::derivative_matrix<N>()")]] [[nodiscard]] constexpr matrix<N + 1, N + 1>
make_derivative_matrix() noexcept {
  return detail::make_derivative_matrix<N>();
}

template <std::size_t N>
inline constexpr matrix<N + 1, N + 1> derivative_matrix_v = detail::make_derivative_matrix<N>();

/// Derivative matrix on P_N (strictly upper triangular).
template <std::size_t N>
[[nodiscard]] constexpr const matrix<N + 1, N + 1>& derivative_matrix() noexcept {
  static_assert(N >= 1, "Chebyshev degree must be >= 1");
  return derivative_matrix_v<N>;
}

/// Antiderivative F with F' = c and F(-1) = 0, i.e. F(xi) = int_{-1}^{xi} c. Degree + 1.
template <std::size_t M>
[[nodiscard]] constexpr std::array<real, M + 1> antiderivative(
    const std::array<real, M>& c) noexcept {
  std::array<real, M + 1> b{};
  auto at = [&](std::size_t k) -> real { return k < M ? c[k] : real{0}; };
  for (std::size_t n = 1; n <= M; ++n) {
    const real lower = (n == 1) ? 2 * at(0) : at(n - 1);
    b[n] = (lower - at(n + 1)) / (2 * static_cast<real>(n));
  }
  // Fix the constant: F(-1) = b_0 + sum_{n>=1} (-1)^n b_n = 0.
  real s = 0;
  for (std::size_t n = 1; n <= M; ++n) s += (n % 2 == 0) ? b[n] : -b[n];
  b[0] = -s;
  return b;
}

/// Weights w with int_{-1}^{1} sum_n c_n T_n dxi = w . c (w_n = 2/(1-n^2), n even).
template <std::size_t M>
[[nodiscard]] constexpr std::array<real, M> integral_weights() noexcept {
  std::array<real, M> w{};
  for (std::size_t n = 0; n < M; n += 2) {
    const real nr = static_cast<real>(n);
    w[n] = 2 / (1 - nr * nr);
  }
  return w;
}

/// Unweighted integral over [-1,1] of the series c.
template <std::size_t M>
[[nodiscard]] constexpr real integral(const std::array<real, M>& c) noexcept {
  real s = 0;
  for (std::size_t n = 0; n < M; n += 2) {
    const real nr = static_cast<real>(n);
    s += 2 * c[n] / (1 - nr * nr);
  }
  return s;
}

}  // namespace stdg::cheb

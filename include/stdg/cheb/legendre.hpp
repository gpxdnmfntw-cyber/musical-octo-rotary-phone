#pragma once
// Conversion between Legendre and Chebyshev coefficients on P_N. Owner: WP L0-A.
//
// Legendre -> Chebyshev: P_j = sum_n A(n,j) T_n with the closed form
//   A(n,j) = (2 - delta_{n0}) lam((j-n)/2) lam((j+n)/2)   for n <= j, j - n even,
//   lam(m) = Gamma(m+1/2) / (sqrt(pi) Gamma(m+1)) = binom(2m, m) / 4^m,
// (B.K. Alpert & V. Rokhlin, "A fast algorithm for the evaluation of Legendre expansions",
// SIAM J. Sci. Stat. Comput. 12 (1991) 158-179). lam satisfies the exact recurrence
// lam(0) = 1, lam(m+1) = lam(m) (2m+1)/(2m+2); all entries are products of positive
// numbers, so they are computed to O(N eps) relative accuracy with no cancellation.
//
// Chebyshev -> Legendre: B = A^{-1}, obtained by back substitution of the upper
// triangular A in long double and rounded once.

#include <array>
#include <cstddef>

#include "stdg/cheb/matrix.hpp"
#include "stdg/core.hpp"

namespace stdg::cheb {
namespace detail {

template <std::size_t N>
constexpr std::array<long double, N + 1> legendre_lambda() noexcept {
  std::array<long double, N + 1> lam{};
  lam[0] = 1.0L;
  for (std::size_t m = 0; m < N; ++m) {
    const long double mr = static_cast<long double>(m);
    lam[m + 1] = lam[m] * (2.0L * mr + 1.0L) / (2.0L * mr + 2.0L);
  }
  return lam;
}

/// Legendre -> Chebyshev matrix in long double (row-major, (N+1)^2).
template <std::size_t N>
constexpr std::array<long double, (N + 1) * (N + 1)> leg_to_cheb_ld() noexcept {
  const auto lam = legendre_lambda<N>();
  std::array<long double, (N + 1) * (N + 1)> A{};
  for (std::size_t j = 0; j <= N; ++j)
    for (std::size_t n = j % 2; n <= j; n += 2)
      A[n * (N + 1) + j] = (n == 0 ? 1.0L : 2.0L) * lam[(j - n) / 2] * lam[(j + n) / 2];
  return A;
}

template <std::size_t N>
constexpr matrix<N + 1, N + 1> make_leg_to_cheb() noexcept {
  const auto A = leg_to_cheb_ld<N>();
  matrix<N + 1, N + 1> R{};
  for (std::size_t i = 0; i < A.size(); ++i) R.a[i] = static_cast<real>(A[i]);
  return R;
}

template <std::size_t N>
constexpr matrix<N + 1, N + 1> make_cheb_to_leg() noexcept {
  constexpr std::size_t n1 = N + 1;
  const auto A = leg_to_cheb_ld<N>();
  // Solve A X = I column by column; A is upper triangular with positive diagonal.
  std::array<long double, n1 * n1> X{};
  for (std::size_t col = 0; col < n1; ++col) {
    for (std::size_t i = n1; i-- > 0;) {
      long double s = (i == col) ? 1.0L : 0.0L;
      for (std::size_t k = i + 1; k < n1; ++k) s -= A[i * n1 + k] * X[k * n1 + col];
      X[i * n1 + col] = s / A[i * n1 + i];
    }
  }
  matrix<n1, n1> R{};
  for (std::size_t i = 0; i < X.size(); ++i) R.a[i] = static_cast<real>(X[i]);
  return R;
}

}  // namespace detail

template <std::size_t N>
inline constexpr matrix<N + 1, N + 1> legendre_to_chebyshev_v = detail::make_leg_to_cheb<N>();
template <std::size_t N>
inline constexpr matrix<N + 1, N + 1> chebyshev_to_legendre_v = detail::make_cheb_to_leg<N>();

/// A with (Chebyshev coefficients) = A * (Legendre coefficients). Column j = P_j in T basis.
template <std::size_t N>
[[nodiscard]] constexpr const matrix<N + 1, N + 1>& legendre_to_chebyshev() noexcept {
  return legendre_to_chebyshev_v<N>;
}

/// B = A^{-1}: (Legendre coefficients) = B * (Chebyshev coefficients).
template <std::size_t N>
[[nodiscard]] constexpr const matrix<N + 1, N + 1>& chebyshev_to_legendre() noexcept {
  return chebyshev_to_legendre_v<N>;
}

}  // namespace stdg::cheb

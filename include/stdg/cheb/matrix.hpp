#pragma once
// Fixed-size dense matrices for the Chebyshev operators. Owner: WP L0-A.
//
// Storage is row-major in a std::array, so matrices live on the stack / in static
// storage and every operation here is allocation-free and constexpr.

#include <array>
#include <cstddef>

#include "stdg/core.hpp"

namespace stdg::cheb {

/// Dense R x C matrix, row-major.
template <std::size_t R, std::size_t C>
struct matrix {
  static constexpr std::size_t rows = R;
  static constexpr std::size_t cols = C;

  std::array<real, R * C> a{};

  constexpr real& operator()(std::size_t i, std::size_t j) noexcept { return a[i * C + j]; }
  constexpr real operator()(std::size_t i, std::size_t j) const noexcept { return a[i * C + j]; }

  friend constexpr bool operator==(const matrix&, const matrix&) = default;
};

/// y = A x.
template <std::size_t R, std::size_t C>
[[nodiscard]] constexpr std::array<real, R> matvec(const matrix<R, C>& A,
                                                  const std::array<real, C>& x) noexcept {
  std::array<real, R> y{};
  for (std::size_t i = 0; i < R; ++i) {
    real s = 0;
    for (std::size_t j = 0; j < C; ++j) s += A(i, j) * x[j];
    y[i] = s;
  }
  return y;
}

/// C = A B.
template <std::size_t R, std::size_t K, std::size_t C>
[[nodiscard]] constexpr matrix<R, C> multiply(const matrix<R, K>& A,
                                              const matrix<K, C>& B) noexcept {
  matrix<R, C> P{};
  for (std::size_t i = 0; i < R; ++i)
    for (std::size_t j = 0; j < C; ++j) {
      real s = 0;
      for (std::size_t k = 0; k < K; ++k) s += A(i, k) * B(k, j);
      P(i, j) = s;
    }
  return P;
}

/// Identity matrix.
template <std::size_t n>
[[nodiscard]] constexpr matrix<n, n> identity() noexcept {
  matrix<n, n> I{};
  for (std::size_t i = 0; i < n; ++i) I(i, i) = 1;
  return I;
}

namespace detail {

/// Inverse of a small nonsingular matrix by Gaussian elimination with partial pivoting,
/// carried out in long double and rounded once to double. Setup-time only (constexpr).
/// The accuracy argument assumes the 80-bit x87 long double; see legendre.hpp.
/// Precondition (checked): no zero pivot is encountered.
template <std::size_t n>
[[nodiscard]] constexpr matrix<n, n> inverse_ld(const std::array<long double, n * n>& A_in) {
  std::array<long double, n * n> A = A_in;
  std::array<long double, n * n> X{};
  for (std::size_t i = 0; i < n; ++i) X[i * n + i] = 1.0L;
  auto absl = [](long double v) { return v < 0 ? -v : v; };
  for (std::size_t k = 0; k < n; ++k) {
    std::size_t p = k;
    for (std::size_t i = k + 1; i < n; ++i)
      if (absl(A[i * n + k]) > absl(A[p * n + k])) p = i;
    if (A[p * n + k] == 0.0L) throw contract_violation("cheb::detail::inverse_ld: singular matrix");
    if (p != k)
      for (std::size_t j = 0; j < n; ++j) {
        const long double t = A[k * n + j];
        A[k * n + j] = A[p * n + j];
        A[p * n + j] = t;
        const long double u = X[k * n + j];
        X[k * n + j] = X[p * n + j];
        X[p * n + j] = u;
      }
    for (std::size_t i = k + 1; i < n; ++i) {
      const long double m = A[i * n + k] / A[k * n + k];
      if (m == 0.0L) continue;
      for (std::size_t j = k; j < n; ++j) A[i * n + j] -= m * A[k * n + j];
      for (std::size_t j = 0; j < n; ++j) X[i * n + j] -= m * X[k * n + j];
    }
  }
  for (std::size_t kk = n; kk-- > 0;) {
    for (std::size_t j = 0; j < n; ++j) {
      long double s = X[kk * n + j];
      for (std::size_t i = kk + 1; i < n; ++i) s -= A[kk * n + i] * X[i * n + j];
      X[kk * n + j] = s / A[kk * n + kk];
    }
  }
  matrix<n, n> R{};
  for (std::size_t i = 0; i < n * n; ++i) R.a[i] = static_cast<real>(X[i]);
  return R;
}

}  // namespace detail
}  // namespace stdg::cheb

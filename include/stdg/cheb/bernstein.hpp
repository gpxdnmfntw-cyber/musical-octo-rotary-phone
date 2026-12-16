#pragma once
// Chebyshev -> Bernstein conversion and Bernstein enclosure of a Chebyshev series.
// Internal operator of stdg::cheb (D15: other bases exist only as internal operators of
// stdg::cheb, never as data). Used for the a-posteriori positivity enclosure of T4 §5.6;
// the same bound serves the fluid DG and conduction positivity checks.
//
// For u(x) = sum_{k=0}^{N} c_k T_k(x) on [-1, 1] and s = (x + 1)/2 in [0, 1],
//     u = sum_{j=0}^{N} b_j B_j^N(s),   B_j^N(s) = C(N, j) s^j (1 - s)^(N - j),
// with the direct closed form (no intermediate basis)
//     b_j = sum_k M_jk c_k,
//     M_jk = C(N, j)^{-1} sum_{i = max(0, j + k - N)}^{min(j, k)} (-1)^(k - i) C(2k, 2i) C(N - k, j - i),
// which follows from T_k(2s - 1) = sum_{i=0}^{k} (-1)^(k-i) C(2k, 2i) s^i (1 - s)^(k-i) and
// degree elevation from k to N. (Checked against exact rational arithmetic for N <= 16 and in
// tests/cheb/test_cheb_bernstein.cpp.) Row 0 gives b_0 = u(-1) and row N gives b_N = u(1).
//
// Enclosure. The Bernstein basis is non-negative and sums to one on [0, 1], so
//     min_j b_j <= min_x u(x),   max_x |u(x)| <= max_j |b_j|;
// min_j b_j >= 0 certifies u >= 0 on [-1, 1]. The sums are formed in long double and rounded
// once per coefficient; the entries of M grow like C(2N, N)/C(N, N/2), so the conversion is
// meant for the slab degrees of this code (N <= 16).

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <span>

#include "stdg/cheb/matrix.hpp"
#include "stdg/core.hpp"

namespace stdg::cheb {
namespace detail {

[[nodiscard]] inline long double binomial_ld(std::size_t n, std::size_t k) noexcept {
  if (k > n) return 0.0L;
  long double b = 1.0L;
  for (std::size_t i = 1; i <= k; ++i) b = b * static_cast<long double>(n - k + i) / static_cast<long double>(i);
  return b;
}

/// Entry M_jk of the degree-N Chebyshev -> Bernstein matrix (see the file comment).
[[nodiscard]] inline long double chebyshev_to_bernstein_entry(std::size_t N, std::size_t j, std::size_t k) noexcept {
  long double s = 0.0L;
  const std::size_t i0 = j + k > N ? j + k - N : 0;
  const std::size_t i1 = std::min(j, k);
  for (std::size_t i = i0; i <= i1; ++i) {
    const long double t = binomial_ld(2 * k, 2 * i) * binomial_ld(N - k, j - i);
    s += ((k - i) % 2 == 0) ? t : -t;
  }
  return s / binomial_ld(N, j);
}

}  // namespace detail

/// (N+1) x (N+1) Chebyshev -> Bernstein matrix of degree N, formed in long double and rounded
/// once per entry.
template <std::size_t N>
[[nodiscard]] const matrix<N + 1, N + 1>& chebyshev_to_bernstein_matrix() {
  static const matrix<N + 1, N + 1> M = [] {
    matrix<N + 1, N + 1> A{};
    for (std::size_t j = 0; j <= N; ++j)
      for (std::size_t k = 0; k <= N; ++k)
        A(j, k) = static_cast<real>(detail::chebyshev_to_bernstein_entry(N, j, k));
    return A;
  }();
  return M;
}

/// Bernstein coefficients b (same length) of the Chebyshev series c of degree c.size() - 1.
inline void chebyshev_to_bernstein(std::span<const real> c, std::span<real> b) {
  expects(!c.empty() && b.size() == c.size(), "chebyshev_to_bernstein: sizes");
  const std::size_t N = c.size() - 1;
  for (std::size_t j = 0; j <= N; ++j) {
    long double s = 0.0L;
    for (std::size_t k = 0; k <= N; ++k)
      s += detail::chebyshev_to_bernstein_entry(N, j, k) * static_cast<long double>(c[k]);
    b[j] = static_cast<real>(s);
  }
}

/// Enclosure of a Chebyshev series on [-1, 1] by its Bernstein coefficients:
/// min <= min_x u(x) and max_abs >= max_x |u(x)|.
struct BernsteinBounds {
  real min = 0;
  real max_abs = 0;
};

[[nodiscard]] inline BernsteinBounds bernstein_bounds(std::span<const real> c) {
  expects(!c.empty(), "bernstein_bounds: empty series");
  const std::size_t N = c.size() - 1;
  BernsteinBounds r{std::numeric_limits<real>::infinity(), 0};
  for (std::size_t j = 0; j <= N; ++j) {
    long double s = 0.0L;
    for (std::size_t k = 0; k <= N; ++k)
      s += detail::chebyshev_to_bernstein_entry(N, j, k) * static_cast<long double>(c[k]);
    const real b = static_cast<real>(s);
    r.min = std::min(r.min, b);
    r.max_abs = std::max(r.max_abs, std::abs(b));
  }
  return r;
}

}  // namespace stdg::cheb

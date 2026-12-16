#pragma once
// Unweighted L^2(-1,1) projection of a Chebyshev series onto P_N. Owner: WP L0-A.
//
// For g in P_K (K = M - 1, M Chebyshev coefficients) the orthogonal projection Pi_N g onto
// P_N in the unweighted inner product (u, v) = int_{-1}^{1} u v dxi is obtained in the
// orthogonal Legendre basis by dropping the modes above N:
//     Pi_N g = A_N [I_{N+1} 0] B_K g,
// where B_K = chebyshev_to_legendre<K> and A_N = legendre_to_chebyshev<N> (legendre.hpp).
// The (N+1) x M matrix is formed in long double and rounded once. Its first N+1 columns
// are set to the identity exactly (B_K is upper triangular, so for m <= N column m of
// A_N [I 0] B_K is A_m B_m e_m = e_m), so Pi_N p == p bitwise for p in P_N padded with
// zeros. Characterisation used by the tests: Pi_N g in P_N and
//     int (g - Pi_N g) T_k = 0, k = 0..N;
// in particular int Pi_N g = int g (k = 0).
//
// This is the projection the Legendre-test lifting and the time-DG slab statements in
// lifting.hpp refer to; it differs from Chebyshev truncation (product_truncated) and
// from CGL interpolation, see the header comment of product.hpp.

#include <array>
#include <cstddef>

#include "stdg/cheb/basis.hpp"
#include "stdg/cheb/legendre.hpp"
#include "stdg/cheb/matrix.hpp"
#include "stdg/core.hpp"

namespace stdg::cheb {
namespace detail {

/// (N+1) x M matrix of Pi_N on series of length M (degree M-1).
template <std::size_t N, std::size_t M>
constexpr matrix<N + 1, M> make_l2_projection() noexcept {
  static_assert(N >= 1, "Chebyshev degree must be >= 1");
  static_assert(M >= 1, "series must have at least one coefficient");
  matrix<N + 1, M> P{};
  if constexpr (M <= N + 1) {
    for (std::size_t m = 0; m < M; ++m) P(m, m) = 1;
  } else {
    constexpr std::size_t K = M - 1;
    const auto A = leg_to_cheb_ld<K>();  // A(n, j) does not depend on the size K
    const auto B = cheb_to_leg_ld<K>();
    for (std::size_t n = 0; n <= N; ++n) {
      P(n, n) = 1;
      for (std::size_t m = N + 1; m < M; ++m) {
        long double s = 0;
        for (std::size_t j = n; j <= N; ++j) s += A[n * M + j] * B[j * M + m];
        P(n, m) = static_cast<real>(s);
      }
    }
  }
  return P;
}

}  // namespace detail

template <std::size_t N, std::size_t M>
inline constexpr matrix<N + 1, M> l2_projection_matrix_v = detail::make_l2_projection<N, M>();

/// Matrix of the unweighted L^2 projection Pi_N from series of length M to P_N.
template <std::size_t N, std::size_t M>
[[nodiscard]] constexpr const matrix<N + 1, M>& l2_projection_matrix() noexcept {
  return l2_projection_matrix_v<N, M>;
}

/// Unweighted L^2(-1,1) projection Pi_N c of the series c (any length M) onto P_N.
/// For M <= N+1 this is the zero-padded copy of c.
template <std::size_t N, std::size_t M>
[[nodiscard]] constexpr coeffs<N> l2_project(const std::array<real, M>& c) noexcept {
  static_assert(N >= 1, "Chebyshev degree must be >= 1");
  if constexpr (M <= N + 1) {
    coeffs<N> r{};
    for (std::size_t m = 0; m < M; ++m) r[m] = c[m];
    return r;
  } else {
    return matvec(l2_projection_matrix<N, M>(), c);
  }
}

}  // namespace stdg::cheb

#pragma once
// Products of Chebyshev series. Owner: WP L0-A.
//
// Linearisation T_m T_n = (T_{m+n} + T_{|m-n|}) / 2 (Mason & Handscomb, "Chebyshev
// Polynomials" (2003), Sect. 2.4.2) gives the exact product in O(MN) operations, and
// xi T_0 = T_1, xi T_n = (T_{n+1} + T_{n-1}) / 2 the multiplication by xi.
//
// Reducing a product to P_N: three different maps (issue #23, item 1).
// For g = ab of degree M > N there are three natural degree-N representatives:
//   * truncation  T_N g  (product_truncated): drop the Chebyshev modes above N. This is
//     the orthogonal projection in the Chebyshev-WEIGHTED space L^2_w, w = (1-x^2)^{-1/2};
//   * L^2 projection  Pi_N g  (l2_project, projection.hpp): orthogonal projection in the
//     UNWEIGHTED L^2(-1,1); computed exactly by dropping the Legendre modes above N;
//   * CGL interpolation  I_N g  (values_to_coeffs of the nodal values, basis.hpp): the
//     collocation used for nonlinear terms (PLAN.md D3).
// They differ in general, and in particular in their integral: int Pi_N g = int g,
// int I_N g = Clenshaw-Curtis quadrature of g (exact for deg g <= N, or N+1 if N is even),
// and int T_N g != int g (e.g. g = T_{N+2}, N even). The Legendre-test lifting and the
// time-DG slab identity u(1) = u_prev + int rhs (lifting.hpp) hold for the P_N right-hand
// side actually passed in; the statement "the slab conserves int f" therefore holds for
// rhs = Pi_N f, while with rhs = I_N f (the scheme of D3) discrete conservation is with
// respect to the interpolated flux (int I_N f), as for collocation DG schemes in general
// (cf. H.L. Atkins & C.-W. Shu, "Quadrature-free implementation of discontinuous Galerkin
// method for hyperbolic equations", AIAA J. 36 (1998) 775-782). See theory chapter T1.

#include <array>
#include <cstddef>

#include "stdg/cheb/basis.hpp"
#include "stdg/cheb/matrix.hpp"
#include "stdg/core.hpp"

namespace stdg::cheb {

/// Exact product of two series of lengths Ma and Mb (degrees Ma-1, Mb-1): length Ma+Mb-1.
/// For two degree-N series the result has degree 2N.
template <std::size_t Ma, std::size_t Mb>
[[nodiscard]] constexpr std::array<real, Ma + Mb - 1> product(const std::array<real, Ma>& a,
                                                              const std::array<real, Mb>& b) noexcept {
  std::array<real, Ma + Mb - 1> p{};
  for (std::size_t m = 0; m < Ma; ++m) {
    const real hm = 0.5 * a[m];
    // T_{m+n} part.
    for (std::size_t n = 0; n < Mb; ++n) p[m + n] += hm * b[n];
    // T_{|m-n|} part, split at n = m so that indices are formed without branches.
    const std::size_t split = m + 1 < Mb ? m + 1 : Mb;
    for (std::size_t n = 0; n < split; ++n) p[m - n] += hm * b[n];
    for (std::size_t n = split; n < Mb; ++n) p[n - m] += hm * b[n];
  }
  return p;
}

/// Product truncated to degree N: the first N+1 Chebyshev coefficients of the exact product.
/// Only the contributing pairs are formed, i.e. this equals truncating product(a, b).
/// NOTE: this is the Chebyshev-weighted L^2 projection of ab, NOT the unweighted L^2
/// projection Pi_N(ab) assumed by the Legendre-test lifting; in particular
/// integral(product_truncated(a, b)) != integral of ab in general. For Pi_N(ab) use
/// l2_project<N>(product(a, b)) (projection.hpp). See the header comment.
template <std::size_t N>
[[nodiscard]] constexpr coeffs<N> product_truncated(const coeffs<N>& a, const coeffs<N>& b) noexcept {
  coeffs<N> p{};
  for (std::size_t m = 0; m <= N; ++m) {
    const real hm = 0.5 * a[m];
    for (std::size_t n = 0; m + n <= N; ++n) p[m + n] += hm * b[n];
    for (std::size_t n = 0; n <= m; ++n) p[m - n] += hm * b[n];
    for (std::size_t n = m + 1; n <= N; ++n) p[n - m] += hm * b[n];
  }
  return p;
}

/// Multiplication by xi: exact, degree raised by one.
template <std::size_t M>
[[nodiscard]] constexpr std::array<real, M + 1> mul_xi(const std::array<real, M>& c) noexcept {
  std::array<real, M + 1> r{};
  for (std::size_t n = 0; n < M; ++n) {
    if (n == 0) {
      r[1] += c[0];
    } else {
      r[n + 1] += 0.5 * c[n];
      r[n - 1] += 0.5 * c[n];
    }
  }
  return r;
}

namespace detail {

/// Matrix of multiplication by xi from P_N to P_{N+1}.
template <std::size_t N>
[[nodiscard]] constexpr matrix<N + 2, N + 1> make_mul_xi_matrix() noexcept {
  static_assert(N >= 1, "Chebyshev degree must be >= 1");
  matrix<N + 2, N + 1> X{};
  for (std::size_t n = 0; n <= N; ++n) {
    coeffs<N> e{};
    e[n] = 1;
    const auto r = mul_xi(e);
    for (std::size_t m = 0; m <= N + 1; ++m) X(m, n) = r[m];
  }
  return X;
}

}  // namespace detail

/// Deprecated: builder moved to detail; use mul_xi_matrix<N>() (static table).
template <std::size_t N>
[[deprecated("use stdg::cheb::mul_xi_matrix<N>()")]] [[nodiscard]] constexpr matrix<N + 2, N + 1>
make_mul_xi_matrix() noexcept {
  return detail::make_mul_xi_matrix<N>();
}

template <std::size_t N>
inline constexpr matrix<N + 2, N + 1> mul_xi_matrix_v = detail::make_mul_xi_matrix<N>();

/// Multiplication by xi, P_N -> P_{N+1}, as an (N+2) x (N+1) matrix.
template <std::size_t N>
[[nodiscard]] constexpr const matrix<N + 2, N + 1>& mul_xi_matrix() noexcept {
  static_assert(N >= 1, "Chebyshev degree must be >= 1");
  return mul_xi_matrix_v<N>;
}

}  // namespace stdg::cheb

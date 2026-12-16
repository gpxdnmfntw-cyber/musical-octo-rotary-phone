#pragma once
// Lifting vectors and the upwind time-DG operator. Owner: WP L0-A.
//
// Lifting vectors. l^+ and l^- in P_N are the Riesz representers of point evaluation at
// xi = +1 and xi = -1 in unweighted L^2(-1,1) restricted to P_N:
//     int_{-1}^{1} l^{+-} p dxi = p(+-1)   for all p in P_N.
// With the orthogonal Legendre basis (||P_j||^2 = 2/(2j+1)) this gives
//     l^{+-} = sum_{j=0}^{N} (2j+1)/2 (+-1)^j P_j.
// The Chebyshev coefficients l^+_n = sum_j A(n,j) (2j+1)/2 (A = Legendre -> Chebyshev
// matrix, legendre.hpp) are sums of non-negative terms, accumulated in long double; by
// parity (A(n,j) = 0 unless n = j mod 2) l^-_n = (-1)^n l^+_n.
//
// Upwind time-DG operator. On a slab tau in [-1,1] the upwind (Legendre-test) DG method
// for u' = f in strong form with lifting reads
//     u' + l^- (u(-1) - u_prev) = g,   g = Pi_N f,
// so L_tau = d/dtau + l^- ev_{-1} : P_N -> P_N, matrix D + l^- (e^-)^T with
// e^-_n = T_n(-1) = (-1)^n. L_tau is nonsingular: testing L_tau u = 0 with u gives
// (u(1)^2 + u(-1)^2)/2 = 0 and then u' = 0. For u' = lambda u the slab-end value is
// the [N/N+1] Pade approximant of exp (P. Lesaint & P.A. Raviart, "On a finite element
// method for solving the neutron transport equation", in: C. de Boor (ed.), Mathematical
// Aspects of Finite Elements in Partial Differential Equations, Academic Press 1974,
// 89-123); tests/cheb/test_cheb_time_dg.cpp verifies this.
//
// Right-hand side and conservation (issue #23, item 1). Integrating the slab equation
// over [-1,1] and using int l^- = 1 gives, for ANY right-hand side g in P_N,
//     u(1) = u_prev + int_{-1}^{1} g.
// Testing with v in P_N gives the weak form int (u' - g) v + (u(-1) - u_prev) v(-1) = 0,
// which is the upwind DG method for u' = f exactly when int g v = int f v for all v in
// P_N, i.e. g = Pi_N f, the UNWEIGHTED L^2 projection (l2_project, projection.hpp). Then
// u(1) = u_prev + int f. Chebyshev truncation (product_truncated) is not Pi_N. With the
// CGL interpolant g = I_N f (nonlinear terms by collocation, PLAN.md D3) the method is a
// collocation variant and u(1) = u_prev + int I_N f: discrete conservation holds with
// respect to the interpolated flux, not int f. See product.hpp and theory chapter T1.
// For deg f <= N - 1 the slab solution is exact: u = u_prev + int_{-1}^{tau} f.

#include <array>
#include <cstddef>

#include "stdg/cheb/basis.hpp"
#include "stdg/cheb/legendre.hpp"
#include "stdg/cheb/matrix.hpp"
#include "stdg/core.hpp"

namespace stdg::cheb {
namespace detail {

template <std::size_t N>
constexpr std::array<long double, N + 1> lift_plus_ld() noexcept {
  static_assert(N >= 1, "Chebyshev degree must be >= 1");
  const auto A = leg_to_cheb_ld<N>();
  std::array<long double, N + 1> l{};
  for (std::size_t n = 0; n <= N; ++n) {
    long double s = 0;
    for (std::size_t j = n; j <= N; j += 2)
      s += A[n * (N + 1) + j] * (2.0L * static_cast<long double>(j) + 1.0L) / 2.0L;
    l[n] = s;
  }
  return l;
}

template <std::size_t N>
constexpr std::array<long double, N + 1> lift_minus_ld() noexcept {
  auto l = lift_plus_ld<N>();
  for (std::size_t n = 1; n <= N; n += 2) l[n] = -l[n];
  return l;
}

template <std::size_t N>
constexpr coeffs<N> round_coeffs(const std::array<long double, N + 1>& v) noexcept {
  coeffs<N> r{};
  for (std::size_t n = 0; n <= N; ++n) r[n] = static_cast<real>(v[n]);
  return r;
}

/// D + l^- (e^-)^T in long double.
template <std::size_t N>
constexpr std::array<long double, (N + 1) * (N + 1)> time_dg_ld() noexcept {
  static_assert(N >= 1, "Chebyshev degree must be >= 1");
  constexpr std::size_t n1 = N + 1;
  const auto lm = lift_minus_ld<N>();
  std::array<long double, n1 * n1> L{};
  for (std::size_t m = 0; m < n1; ++m)
    for (std::size_t n = 0; n < n1; ++n) L[m * n1 + n] = lm[m] * ((n % 2 == 0) ? 1.0L : -1.0L);
  // Derivative of T_n: 2n T_{n-1} + 2n T_{n-3} + ..., with the T_0 term halved.
  for (std::size_t n = 1; n < n1; ++n)
    for (std::size_t m = n - 1;; m -= 2) {
      L[m * n1 + n] += (m == 0 ? 1.0L : 2.0L) * static_cast<long double>(n);
      if (m < 2) break;
    }
  return L;
}

template <std::size_t N>
constexpr matrix<N + 1, N + 1> make_time_dg() noexcept {
  const auto L = time_dg_ld<N>();
  matrix<N + 1, N + 1> R{};
  for (std::size_t i = 0; i < L.size(); ++i) R.a[i] = static_cast<real>(L[i]);
  return R;
}

}  // namespace detail

template <std::size_t N>
inline constexpr coeffs<N> lift_plus_v = detail::round_coeffs<N>(detail::lift_plus_ld<N>());
template <std::size_t N>
inline constexpr coeffs<N> lift_minus_v = detail::round_coeffs<N>(detail::lift_minus_ld<N>());
template <std::size_t N>
inline constexpr matrix<N + 1, N + 1> time_dg_operator_v = detail::make_time_dg<N>();
template <std::size_t N>
inline constexpr matrix<N + 1, N + 1> time_dg_inverse_v =
    detail::inverse_ld<N + 1>(detail::time_dg_ld<N>());

/// Chebyshev coefficients of l^+ (Riesz representer of evaluation at xi = +1 on P_N).
template <std::size_t N>
[[nodiscard]] constexpr const coeffs<N>& lift_plus() noexcept {
  static_assert(N >= 1, "Chebyshev degree must be >= 1");
  return lift_plus_v<N>;
}

/// Chebyshev coefficients of l^- (Riesz representer of evaluation at xi = -1 on P_N).
template <std::size_t N>
[[nodiscard]] constexpr const coeffs<N>& lift_minus() noexcept {
  static_assert(N >= 1, "Chebyshev degree must be >= 1");
  return lift_minus_v<N>;
}

/// Upwind time-DG operator L_tau = d/dtau + l^- ev_{-1} on P_N (coefficient space).
template <std::size_t N>
[[nodiscard]] constexpr const matrix<N + 1, N + 1>& time_dg_operator() noexcept {
  static_assert(N >= 1, "Chebyshev degree must be >= 1");
  return time_dg_operator_v<N>;
}

/// L_tau^{-1}; the slab solution of u' = f with inflow value u_prev is
/// u = L_tau^{-1} (g + l^- u_prev) with g = Pi_N f in P_N (l2_project); for any g in P_N
/// the slab end value is u(1) = u_prev + int g (see the header comment).
template <std::size_t N>
[[nodiscard]] constexpr const matrix<N + 1, N + 1>& time_dg_inverse() noexcept {
  static_assert(N >= 1, "Chebyshev degree must be >= 1");
  return time_dg_inverse_v<N>;
}

}  // namespace stdg::cheb

#pragma once
// Subcell objects of a degree-N Chebyshev element on the CGL(N+1) grid. Owner: WP L1-D.
//
// The N+2 Chebyshev-Gauss-Lobatto nodes of degree N+1, in ascending order
//     e_a = -cos(pi a / (N+1)),  a = 0..N+1,
// cut [-1,1] into N+1 subcells I_a = [e_a, e_{a+1}] of size h_a. For p in P_N (Chebyshev
// coefficients c):
//   * subcell averages  w_a = (1/h_a) int_{I_a} p = (A c)_a  with the exact matrix
//     A(a, j) = (F_j(e_{a+1}) - F_j(e_a)) / h_a, F_j the Chebyshev antiderivative of T_j.
//     A is invertible: the averages determine the degree-(N+1) antiderivative at N+2 nodes.
//     So "the P_N polynomial with given subcell averages" is well defined; this is how a
//     troubled element keeps Chebyshev coefficients as its stored data (D15);
//   * time levels: E(b, k) = T_k(e_{b+1}), b = 0..N: values at the N+1 upper subcell edges
//     (the last one is tau = +1); invertible (N+1 distinct points);
//   * the unweighted L2 projection onto P_N of a function that is piecewise constant on
//     the subcells: coefficients P g, P = G^{-1} A^T diag(h), G(i,j) = int T_i T_j, so that
//     int (P g) q = sum_a g_a int_{I_a} q for all q in P_N; in particular the integral of
//     P g equals sum_a h_a g_a (conservation at mixed DG / subcell faces).
// Everything is built from Chebyshev antiderivatives and evaluations of stdg::cheb.

#include <array>
#include <cmath>
#include <cstddef>
#include <numbers>

#include "stdg/cheb/calculus.hpp"
#include "stdg/cheb/matrix.hpp"
#include "stdg/cheb/runtime.hpp"
#include "stdg/core.hpp"

namespace stdg::cheb {

namespace detail {

template <std::size_t N>
std::array<long double, N + 2> subcell_edges_ld() {
  std::array<long double, N + 2> e{};
  // -cos(pi a/(N+1)) = sin(pi (2a - (N+1)) / (2 (N+1))): exactly antisymmetric
  const long double h = std::numbers::pi_v<long double> / (2.0L * static_cast<long double>(N + 1));
  for (std::size_t a = 0; a <= N + 1; ++a)
    e[a] = std::sin((2.0L * static_cast<long double>(a) - static_cast<long double>(N + 1)) * h);
  return e;
}

/// T_j(x) and its antiderivative F_j (any constant) in long double, by the recurrences.
template <std::size_t N>
std::array<long double, N + 2> cheb_values_ld(long double x) {
  std::array<long double, N + 2> t{};
  t[0] = 1;
  t[1] = x;
  for (std::size_t n = 2; n <= N + 1; ++n) t[n] = 2 * x * t[n - 1] - t[n - 2];
  return t;
}

inline long double antiderivative_T_ld(std::size_t j, const long double* t) {
  // int T_0 = T_1, int T_1 = T_2/4 (+const), int T_j = T_{j+1}/(2(j+1)) - T_{j-1}/(2(j-1))
  if (j == 0) return t[1];
  if (j == 1) return t[2] / 4;
  const auto jl = static_cast<long double>(j);
  return t[j + 1] / (2 * (jl + 1)) - t[j - 1] / (2 * (jl - 1));
}

template <std::size_t N>
std::array<long double, (N + 1) * (N + 1)> subcell_average_ld() {
  const auto e = subcell_edges_ld<N>();
  std::array<long double, (N + 1) * (N + 1)> A{};
  for (std::size_t a = 0; a <= N; ++a) {
    const auto t0 = cheb_values_ld<N>(e[a]);
    const auto t1 = cheb_values_ld<N>(e[a + 1]);
    for (std::size_t j = 0; j <= N; ++j)
      A[a * (N + 1) + j] =
          (antiderivative_T_ld(j, t1.data()) - antiderivative_T_ld(j, t0.data())) / (e[a + 1] - e[a]);
  }
  return A;
}

template <std::size_t N>
std::array<long double, (N + 1) * (N + 1)> time_level_ld() {
  const auto e = subcell_edges_ld<N>();
  std::array<long double, (N + 1) * (N + 1)> E{};
  for (std::size_t b = 0; b <= N; ++b) {
    const auto t = cheb_values_ld<N>(e[b + 1]);
    for (std::size_t k = 0; k <= N; ++k) E[b * (N + 1) + k] = t[k];
  }
  return E;
}

template <std::size_t n>
matrix<n, n> round_matrix(const std::array<long double, n * n>& A) {
  matrix<n, n> M{};
  for (std::size_t i = 0; i < n * n; ++i) M.a[i] = static_cast<real>(A[i]);
  return M;
}

}  // namespace detail

/// Subcell edges e_0 = -1 < ... < e_{N+1} = +1 (CGL nodes of degree N+1, ascending).
template <std::size_t N>
[[nodiscard]] const std::array<real, N + 2>& subcell_edges() {
  static const std::array<real, N + 2> e = [] {
    const auto l = detail::subcell_edges_ld<N>();
    std::array<real, N + 2> r{};
    for (std::size_t a = 0; a <= N + 1; ++a) r[a] = static_cast<real>(l[a]);
    r[0] = -1;
    r[N + 1] = 1;
    return r;
  }();
  return e;
}

/// Subcell sizes h_a = e_{a+1} - e_a (sum = 2).
template <std::size_t N>
[[nodiscard]] const std::array<real, N + 1>& subcell_sizes() {
  static const std::array<real, N + 1> h = [] {
    const auto l = detail::subcell_edges_ld<N>();
    std::array<real, N + 1> r{};
    for (std::size_t a = 0; a <= N; ++a) r[a] = static_cast<real>(l[a + 1] - l[a]);
    return r;
  }();
  return h;
}

/// A: Chebyshev coefficients (degree N) -> exact averages over the N+1 subcells.
template <std::size_t N>
[[nodiscard]] const matrix<N + 1, N + 1>& subcell_average_matrix() {
  static const matrix<N + 1, N + 1> A = detail::round_matrix<N + 1>(detail::subcell_average_ld<N>());
  return A;
}

/// A^{-1}: subcell averages -> Chebyshev coefficients of the unique P_N polynomial.
template <std::size_t N>
[[nodiscard]] const matrix<N + 1, N + 1>& subcell_reconstruction_matrix() {
  static const matrix<N + 1, N + 1> R = detail::inverse_ld<N + 1>(detail::subcell_average_ld<N>());
  return R;
}

/// E: Chebyshev coefficients (degree N) -> values at the upper subcell edges e_1..e_{N+1}.
template <std::size_t N>
[[nodiscard]] const matrix<N + 1, N + 1>& subcell_level_matrix() {
  static const matrix<N + 1, N + 1> E = detail::round_matrix<N + 1>(detail::time_level_ld<N>());
  return E;
}

/// E^{-1}: values at e_1..e_{N+1} -> Chebyshev coefficients (degree N).
template <std::size_t N>
[[nodiscard]] const matrix<N + 1, N + 1>& subcell_level_inverse() {
  static const matrix<N + 1, N + 1> R = detail::inverse_ld<N + 1>(detail::time_level_ld<N>());
  return R;
}

/// P: values of a subcell-wise constant function -> Chebyshev coefficients of its
/// unweighted L2 projection onto P_N.
template <std::size_t N>
[[nodiscard]] const matrix<N + 1, N + 1>& subcell_constant_projection_matrix() {
  static const matrix<N + 1, N + 1> P = [] {
    constexpr std::size_t n = N + 1;
    std::array<long double, n * n> G{};
    auto w = [](std::size_t m) -> long double {  // int T_m
      if (m % 2 == 1) return 0.0L;
      const auto ml = static_cast<long double>(m);
      return 2.0L / (1.0L - ml * ml);
    };
    for (std::size_t i = 0; i < n; ++i)
      for (std::size_t j = 0; j < n; ++j)
        G[i * n + j] = 0.5L * (w(i + j) + w(i > j ? i - j : j - i));
    const matrix<n, n> Gi = detail::inverse_ld<n>(G);
    const auto A = detail::subcell_average_ld<N>();
    const auto e = detail::subcell_edges_ld<N>();
    matrix<n, n> R{};
    for (std::size_t i = 0; i < n; ++i)
      for (std::size_t a = 0; a < n; ++a) {
        long double s = 0;
        for (std::size_t j = 0; j < n; ++j)
          s += static_cast<long double>(Gi(i, j)) * A[a * n + j] * (e[a + 1] - e[a]);
        R(i, a) = static_cast<real>(s);
      }
    return R;
  }();
  return P;
}

}  // namespace stdg::cheb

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
#include "stdg/cheb/runtime.hpp"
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
  cheb::cgl_nodes(N, x);
  return x;
}

}  // namespace detail

/// CGL nodes xi_k = cos(pi k/N), k = 0..N (descending, xi_0 = 1, xi_N = -1).
template <std::size_t N>
[[nodiscard]] const std::array<real, N + 1>& cgl_nodes() {
  static_assert(N >= 1, "Chebyshev degree must be >= 1");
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
  static_assert(N >= 1, "Chebyshev degree must be >= 1");
  static const matrix<N + 1, N + 1> V = detail::make_coeffs_to_values<N>();
  return V;
}

/// Inverse of coeffs_to_values_matrix (DCT-I): coefficients of the CGL interpolant.
template <std::size_t N>
[[nodiscard]] const matrix<N + 1, N + 1>& values_to_coeffs_matrix() {
  static_assert(N >= 1, "Chebyshev degree must be >= 1");
  static const matrix<N + 1, N + 1> F = detail::make_values_to_coeffs<N>();
  return F;
}

namespace detail {

template <std::size_t N, std::size_t M>
matrix<M + 1, N + 1> make_padded_values() {
  matrix<M + 1, N + 1> V{};
  for (std::size_t k = 0; k <= M; ++k)
    for (std::size_t n = 0; n <= N; ++n) V(k, n) = cos_pi_frac<M>(n * k);  // T_n(x_k^M)
  return V;
}

}  // namespace detail

/// Padded evaluation matrix V(k, n) = T_n(x_k^M), x_k^M = cos(pi k/M), k = 0..M, n = 0..N
/// ((M+1) x (N+1), M >= N): values at the M+1 CGL nodes of a degree-N series = V * c.
/// For M = N this is coeffs_to_values_matrix<N>(). Evaluating a polynomial product of
/// total degree <= M at these nodes and applying values_to_coeffs_matrix<M>() recovers it
/// exactly (padding, PLAN.md D15).
template <std::size_t N, std::size_t M>
[[nodiscard]] const matrix<M + 1, N + 1>& padded_values_matrix() {
  static_assert(N >= 1 && M >= N, "padded evaluation needs 1 <= N <= M");
  static const matrix<M + 1, N + 1> V = detail::make_padded_values<N, M>();
  return V;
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
  return detail::eval_kernel(c.data(), M, x);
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

/// End point of [-1, 1] selected by trace_functional.
enum class endpoint : int { minus = -1, plus = 1 };

/// Row vector e with e . c = trace at xi = +1 (endpoint::plus) or xi = -1 (endpoint::minus).
template <std::size_t N>
[[nodiscard]] constexpr coeffs<N> trace_functional(endpoint side) noexcept {
  static_assert(N >= 1, "Chebyshev degree must be >= 1");
  coeffs<N> e{};
  for (std::size_t n = 0; n <= N; ++n) e[n] = (side == endpoint::minus && n % 2 == 1) ? -1.0 : 1.0;
  return e;
}

/// Row vector e with e . c = trace at +1 (sign = +1) or -1 (sign = -1).
/// Throws contract_violation for any other sign (in a constant expression: does not
/// compile). Prefer the endpoint overload.
template <std::size_t N>
[[nodiscard]] constexpr coeffs<N> trace_functional(int sign) {
  if (sign != 1 && sign != -1)
    throw contract_violation("cheb::trace_functional: sign must be +1 or -1");
  return trace_functional<N>(sign < 0 ? endpoint::minus : endpoint::plus);
}

/// Basis values [T_0(x), ..., T_N(x)] by the three-term recurrence
/// T_{n+1} = 2x T_n - T_{n-1}, for any real x. With this vector b, b . c = sum_n c_n T_n(x),
/// i.e. point evaluation as a linear functional (exact at x = +-1, where T_n = (+-1)^n).
template <std::size_t N>
[[nodiscard]] constexpr coeffs<N> basis_values(real x) noexcept {
  static_assert(N >= 1, "Chebyshev degree must be >= 1");
  coeffs<N> t{};
  t[0] = 1;
  t[1] = x;
  for (std::size_t n = 1; n < N; ++n) t[n + 1] = 2 * x * t[n] - t[n - 1];
  return t;
}

/// Derivative values [T_0'(x), ..., T_N'(x)] by the differentiated recurrence
/// T_{n+1}' = 2 T_n + 2x T_n' - T_{n-1}', for any real x (exact at x = +-1, where
/// T_n'(+-1) = (+-1)^{n+1} n^2).
template <std::size_t N>
[[nodiscard]] constexpr coeffs<N> basis_derivative_values(real x) noexcept {
  static_assert(N >= 1, "Chebyshev degree must be >= 1");
  const coeffs<N> t = basis_values<N>(x);
  coeffs<N> d{};
  d[0] = 0;
  d[1] = 1;
  for (std::size_t n = 1; n < N; ++n) d[n + 1] = 2 * t[n] + 2 * x * d[n] - d[n - 1];
  return d;
}

/// basis_values as a 1 x (N+1) matrix. Applied along an axis of a coefficient tensor
/// (tensor.hpp) it evaluates that coordinate at x, e.g. for a 2D patch c with extents
/// (N+1, M+1): apply_axis<1>(basis_row<M>(y), apply_axis<0>(basis_row<N>(x), c))[0]
/// = sum_ij c_ij T_i(x) T_j(y).
template <std::size_t N>
[[nodiscard]] constexpr matrix<1, N + 1> basis_row(real x) noexcept {
  return matrix<1, N + 1>{basis_values<N>(x)};
}

/// basis_derivative_values as a 1 x (N+1) matrix (d/dxi of the point evaluation).
template <std::size_t N>
[[nodiscard]] constexpr matrix<1, N + 1> basis_derivative_row(real x) noexcept {
  return matrix<1, N + 1>{basis_derivative_values<N>(x)};
}

}  // namespace stdg::cheb

#pragma once
// Runtime-degree Chebyshev kernels (WP L1-0, issue #32). Span-based and allocation-free.
//
// The compile-time templates of basis.hpp / calculus.hpp are thin wrappers around the
// kernels here (eval, derivative, antiderivative, cgl_nodes), so one implementation serves
// both; the geometry fitter, which picks its degree from a tolerance at run time, calls the
// span overloads directly.
//
// Conventions as in basis.hpp: coefficients c[0..n-1] multiply T_0..T_{n-1}; CGL nodes
// xi_k = cos(pi k/N), k = 0..N, descending.
//
// References: J.C. Mason & D.C. Handscomb, "Chebyshev Polynomials", Chapman & Hall/CRC
// (2003), Sect. 2.4 (Clenshaw, derivative, integral) and 6.3 (DCT-I on Gauss-Lobatto points).

#include <cmath>
#include <cstddef>
#include <numbers>
#include <span>

#include "stdg/core.hpp"

namespace stdg::cheb {
namespace detail {

constexpr real eval_kernel(const real* c, std::size_t n, real x) noexcept {
  if (n == 0) return 0;
  real b1 = 0, b2 = 0;
  const real two_x = 2 * x;
  for (std::size_t k = n - 1; k >= 1; --k) {
    const real b0 = c[k] + two_x * b1 - b2;
    b2 = b1;
    b1 = b0;
  }
  return c[0] + x * b1 - b2;
}

/// out (n entries) = coefficients of the derivative of the n-term series c; top entry 0.
constexpr void derivative_kernel(const real* c, std::size_t n, real* d) noexcept {
  for (std::size_t i = 0; i < n; ++i) d[i] = 0;
  if (n >= 2) {
    // d_{k-1} = d_{k+1} + 2 k c_k, k = n-1, ..., 1, with d_{n-1} = d_n = 0.
    real dp1 = 0, dk = 0;
    for (std::size_t k = n - 1; k >= 1; --k) {
      const real dm1 = dp1 + 2 * static_cast<real>(k) * c[k];
      d[k - 1] = dm1;
      dp1 = dk;
      dk = dm1;
    }
    d[0] *= 0.5;
  }
}

/// b (n+1 entries) = antiderivative of the n-term series c with F(-1) = 0.
constexpr void antiderivative_kernel(const real* c, std::size_t n, real* b) noexcept {
  for (std::size_t i = 0; i <= n; ++i) b[i] = 0;
  auto at = [&](std::size_t k) -> real { return k < n ? c[k] : real{0}; };
  for (std::size_t k = 1; k <= n; ++k) {
    const real lower = (k == 1) ? 2 * at(0) : at(k - 1);
    b[k] = (lower - at(k + 1)) / (2 * static_cast<real>(k));
  }
  real s = 0;  // value of sum_{k>=1} b_k T_k at -1
  for (std::size_t k = 1; k <= n; ++k) s += (k % 2 == 0) ? b[k] : -b[k];
  b[0] = -s;
}

/// cos(pi m / N) for any integer m >= 0 by exact index reduction and the symmetric sine
/// form sin(pi (N - 2m') / (2N)): exactly antisymmetric, exactly 0 at the midpoint.
[[nodiscard]] inline real cos_pi_frac_rt(std::size_t N, std::size_t m) noexcept {
  m %= 2 * N;
  if (m > N) m = 2 * N - m;
  const long double h = std::numbers::pi_v<long double> / (2.0L * static_cast<long double>(N));
  const long double a = (static_cast<long double>(N) - 2.0L * static_cast<long double>(m)) * h;
  return static_cast<real>(std::sin(a));
}

}  // namespace detail

/// Chebyshev series sum_{k<n} c_k T_k(x) by the Clenshaw recurrence (Mason & Handscomb
/// Sect. 2.4.1); 0 for an empty series. Valid for any x. Allocation-free.
[[nodiscard]] constexpr real eval(std::span<const real> c, real x) noexcept {
  return detail::eval_kernel(c.data(), c.size(), x);
}

/// CGL nodes cos(pi k/N), k = 0..N, into out (size N+1, N >= 1); exactly antisymmetric.
inline void cgl_nodes(std::size_t N, std::span<real> out) {
  expects(N >= 1 && out.size() == N + 1, "cheb::cgl_nodes: need N >= 1 and out.size() == N+1");
  const long double h = std::numbers::pi_v<long double> / (2.0L * static_cast<long double>(N));
  for (std::size_t k = 0; k <= N; ++k) {
    const long double m = static_cast<long double>(N) - 2.0L * static_cast<long double>(k);
    out[k] = static_cast<real>(std::sin(m * h));
  }
}

/// Nodal values f_k = f(xi_k), k = 0..N, at the CGL nodes -> coefficients c_0..c_N of the
/// interpolant (DCT-I, O(N^2), no allocation):
///   c_n = (2 / (N gamma_n)) sum''_k f_k cos(pi n k / N),  gamma_0 = gamma_N = 2, else 1,
/// where '' halves the k = 0 and k = N terms. c.size() == f.size() == N+1, N >= 1; f and
/// c must not overlap.
inline void values_to_coeffs(std::span<const real> f, std::span<real> c) {
  expects(f.size() >= 2 && c.size() == f.size(),
          "cheb::values_to_coeffs: need f.size() == c.size() >= 2");
  const std::size_t N = f.size() - 1;
  const real Nr = static_cast<real>(N);
  for (std::size_t n = 0; n <= N; ++n) {
    const real gn = (n == 0 || n == N) ? 2.0 : 1.0;
    real s = 0;
    for (std::size_t k = 0; k <= N; ++k) {
      const real wk = (k == 0 || k == N) ? 0.5 : 1.0;
      s += (2.0 * wk / (Nr * gn) * detail::cos_pi_frac_rt(N, n * k)) * f[k];
    }
    c[n] = s;
  }
}

/// Clenshaw-Curtis weights of the CGL nodes (out, size N+1, N >= 1):
///   int_{-1}^{1} p dxi = sum_j w_j p(xi_j)  for every polynomial p of degree <= N,
/// computed as w_j = sum_m (int T_m) (V^{-1})_{m j} with int T_m = 2/(1-m^2) (m even), using
/// the DCT-I of values_to_coeffs (Mason & Handscomb Sect. 6.3). Symmetric up to rounding,
/// sum 2. O(N^2), no allocation.
inline void cgl_integral_weights(std::size_t N, std::span<real> out) {
  expects(N >= 1 && out.size() == N + 1,
          "cheb::cgl_integral_weights: need N >= 1 and out.size() == N+1");
  const real Nr = static_cast<real>(N);
  for (std::size_t k = 0; k <= N; ++k) {
    const real wk = (k == 0 || k == N) ? 0.5 : 1.0;
    real s = 0;
    for (std::size_t n = 0; n <= N; n += 2) {
      const real gn = (n == 0 || n == N) ? 2.0 : 1.0;
      const real nr = static_cast<real>(n);
      s += (2.0 / (1.0 - nr * nr)) * (2.0 * wk / (Nr * gn)) * detail::cos_pi_frac_rt(N, n * k);
    }
    out[k] = s;
  }
}

/// Coefficients of d/dxi of the series `in`; out has the same length (top entry 0).
/// in and out must not overlap.
inline void derivative(std::span<const real> in, std::span<real> out) {
  expects(out.size() == in.size(), "cheb::derivative: out.size() must equal in.size()");
  detail::derivative_kernel(in.data(), in.size(), out.data());
}

/// Antiderivative F with F' = in and F(-1) = 0; out has in.size()+1 entries.
/// in and out must not overlap.
inline void antiderivative(std::span<const real> in, std::span<real> out) {
  expects(out.size() == in.size() + 1, "cheb::antiderivative: out.size() must be in.size()+1");
  detail::antiderivative_kernel(in.data(), in.size(), out.data());
}

}  // namespace stdg::cheb

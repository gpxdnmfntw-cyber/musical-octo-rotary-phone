#pragma once
// Compatibility layer of the centerline fitter (WP L0-B, issue #3). The runtime-degree
// Chebyshev kernels now live in stdg::cheb (stdg/cheb/runtime.hpp) and the dense linear
// algebra in stdg::la (stdg/la/dense.hpp) (issue #32); this header keeps the old
// stdg::geom::detail names as thin forwarders (vector-returning conveniences).

#include <cstddef>
#include <span>
#include <vector>

#include "stdg/cheb/runtime.hpp"
#include "stdg/core.hpp"
#include "stdg/la/dense.hpp"

namespace stdg::geom::detail {

using la::ConstrainedLS;
using la::constrained_lsq;
using la::Dense;
using la::HouseholderQR;

/// Clenshaw evaluation of sum_{k<n} c[k] T_k(x) (pointer form of cheb::eval).
[[nodiscard]] inline real clenshaw(const real* c, std::size_t n, real x) noexcept {
  return cheb::eval(std::span<const real>(c, n), x);
}

/// CGL nodes cos(pi k/N), k = 0..N.
[[nodiscard]] inline std::vector<real> cgl_nodes(std::size_t N) {
  std::vector<real> x(N + 1);
  cheb::cgl_nodes(N, x);
  return x;
}

/// Nodal values at the CGL nodes -> coefficients (DCT-I).
[[nodiscard]] inline std::vector<real> values_to_coeffs(std::span<const real> f) {
  std::vector<real> c(f.size());
  cheb::values_to_coeffs(f, c);
  return c;
}

/// Coefficients of the derivative series (n coefficients in, n-1 out; empty for n <= 1).
[[nodiscard]] inline std::vector<real> derivative_coeffs(std::span<const real> c) {
  if (c.size() <= 1) return {};
  std::vector<real> d(c.size());
  cheb::derivative(c, d);
  d.pop_back();  // the top coefficient of the derivative is zero
  return d;
}

/// Antiderivative series vanishing at x = -1 (n coefficients in, n+1 out).
[[nodiscard]] inline std::vector<real> antiderivative_coeffs(std::span<const real> c) {
  std::vector<real> b(c.size() + 1);
  cheb::antiderivative(c, b);
  return b;
}

}  // namespace stdg::geom::detail

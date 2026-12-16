#pragma once
// Shared helpers for the Euler kernel tests (WP L1-A, issue #38).

#include <algorithm>
#include <array>
#include <cmath>
#include <functional>

#include "stdg/euler/euler.hpp"
#include "test_util.hpp"

namespace stdg::euler::test {

/// EOS with nonzero second derivatives, used to exercise the derivative chain:
/// p = (gamma - 1) rho e (1 + b rho) + a rho^2.
struct nonlinear_test_eos {
  real gamma = 1.3;
  real a = 0.2;
  real b = 0.1;
  [[nodiscard]] eos_point pressure(real rho, real e) const noexcept {
    const real g1 = gamma - 1;
    return {g1 * rho * e * (1 + b * rho) + a * rho * rho,
            g1 * e * (1 + 2 * b * rho) + 2 * a * rho,
            g1 * rho * (1 + b * rho),
            2 * g1 * e * b + 2 * a,
            g1 * (1 + 2 * b * rho),
            0};
  }
  [[nodiscard]] real internal_energy(real rho, real p) const noexcept {
    return (p - a * rho * rho) / ((gamma - 1) * rho * (1 + b * rho));
  }
};
static_assert(Eos<nonlinear_test_eos>);

/// Fourth-order central difference Jacobian of F: R^3 -> R^3 at x.
inline mat3 fd_jacobian(const std::function<vec3<real>(const vec3<real>&)>& F, const vec3<real>& x) {
  mat3 J{};
  for (std::size_t j = 0; j < 3; ++j) {
    const real h = 1e-4 * (std::abs(x[j]) + 1e-3);
    auto at = [&](real s) {
      vec3<real> y = x;
      y[j] += s * h;
      return F(y);
    };
    const auto p1 = at(1), m1 = at(-1), p2 = at(2), m2 = at(-2);
    for (std::size_t i = 0; i < 3; ++i) J[i][j] = (8 * (p1[i] - m1[i]) - (p2[i] - m2[i])) / (12 * h);
  }
  return J;
}

/// max_ij |A_ij - B_ij| / (scale + max |B|).
inline real rel_diff(const mat3& A, const mat3& B) {
  real d = 0, s = 0;
  for (std::size_t i = 0; i < 3; ++i)
    for (std::size_t j = 0; j < 3; ++j) {
      d = std::max(d, std::abs(A[i][j] - B[i][j]));
      s = std::max(s, std::abs(B[i][j]));
    }
  return d / (s > 0 ? s : 1);
}

inline real max_abs(const vec3<real>& v) {
  return std::max({std::abs(v[0]), std::abs(v[1]), std::abs(v[2])});
}

/// Deterministic pseudo-random numbers in [lo, hi) (LCG; reproducible across platforms).
struct rng {
  unsigned long long s = 12345;
  real operator()(real lo, real hi) {
    s = s * 6364136223846793005ULL + 1442695040888963407ULL;
    const real u = static_cast<real>(s >> 11) * (1.0 / 9007199254740992.0);
    return lo + (hi - lo) * u;
  }
};

}  // namespace stdg::euler::test

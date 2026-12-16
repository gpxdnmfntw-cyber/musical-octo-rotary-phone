#pragma once
// Shared helpers of the n-phase Baer-Nunziato kernel tests (WP-BN, issue #80).

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdio>
#include <limits>
#include <span>
#include <tuple>
#include <vector>

#include "stdg/bn/bn.hpp"
#include "test_util.hpp"

namespace stdg::bn::test {

using cplx = std::complex<real>;
inline constexpr real eps = std::numeric_limits<real>::epsilon();

// Stiffened-gas parameters of the T2 check scripts (docs/theory/checks/t2_model.py,
// SG_PARAMS); T2 states that these values are illustrative.
inline constexpr stiffened_gas water{2.35, 1.0e9, 1816.0, -1167.0e3, 0.0};
inline constexpr stiffened_gas steam{1.43, 0.0, 1040.0, 2030.0e3, 0.0};
inline constexpr stiffened_gas gas4{1.67, 0.0, 3116.0, 0.0, 0.0};

using law1 = law<stiffened_gas>;
using law2 = law<stiffened_gas, stiffened_gas>;
using law3 = law<stiffened_gas, stiffened_gas, stiffened_gas>;
using law4 = law<stiffened_gas, stiffened_gas, stiffened_gas, stiffened_gas>;

inline law1 make_law1() { return law1(std::tuple{water}); }
inline law2 make_law2() { return law2(std::tuple{water, steam}); }
inline law3 make_law3() { return law3(std::tuple{water, steam, nitrogen()}); }
inline law4 make_law4() { return law4(std::tuple{water, steam, nitrogen(), gas4}); }

/// Deterministic pseudo-random numbers in [lo, hi) (LCG; reproducible across platforms).
struct rng {
  unsigned long long s = 12345;
  real operator()(real lo, real hi) {
    s = s * 6364136223846793005ULL + 1442695040888963407ULL;
    const real u = static_cast<real>(s >> 11) * (1.0 / 9007199254740992.0);
    return lo + (hi - lo) * u;
  }
};

/// Random primitive data: every volume fraction >= 0.1/n, densities of water / gases at
/// reactor-like conditions, velocities of some 10 m/s, pressures around 7 MPa.
/// `spread` scales the pressure and velocity differences between the phases.
template <std::size_t n>
[[nodiscard]] primitive_data<n> random_data(rng& r, real spread = 1.0) {
  primitive_data<n> w{};
  real sum = 0;
  for (std::size_t k = 0; k < n; ++k) {
    w.alpha[k] = r(0.1, 1.0);
    sum += w.alpha[k];
  }
  const real u0 = r(-30, 30), p0 = 7.0e6 * r(0.7, 1.3);
  for (std::size_t k = 0; k < n; ++k) {
    w.alpha[k] /= sum;
    w.rho[k] = k == 0 ? r(700, 900) : r(20, 60);
    w.u[k] = u0 + spread * r(-20, 20);
    w.p[k] = p0 * (1.0 + spread * r(-0.2, 0.2));
  }
  return w;
}

template <std::size_t m>
[[nodiscard]] real max_abs(const std::array<real, m>& v) {
  real s = 0;
  for (real x : v) s = std::max(s, std::abs(x));
  return s;
}
template <std::size_t m>
[[nodiscard]] real max_diff(const std::array<real, m>& a, const std::array<real, m>& b) {
  real s = 0;
  for (std::size_t i = 0; i < m; ++i) s = std::max(s, std::abs(a[i] - b[i]));
  return s;
}

/// Complex-step Jacobian of F: C^m -> C^k at the real point x: J[i][j] = Im F_i(x + i h e_j)/h.
/// The step is so small that the truncation error h^2 is below round-off.
template <std::size_t k, std::size_t m, class F>
[[nodiscard]] std::array<std::array<real, m>, k> complex_step(F&& f, const std::array<real, m>& x) {
  std::array<std::array<real, m>, k> J{};
  for (std::size_t j = 0; j < m; ++j) {
    std::array<cplx, m> z{};
    for (std::size_t i = 0; i < m; ++i) z[i] = cplx(x[i], 0.0);
    const real h = 1e-30 * (std::abs(x[j]) > 0 ? std::abs(x[j]) : 1.0);
    z[j] = cplx(x[j], h);
    const std::array<cplx, k> y = f(z);
    for (std::size_t i = 0; i < k; ++i) J[i][j] = y[i].imag() / h;
  }
  return J;
}

/// Row scales of a Jacobian: scale_i = max_j |B_ij x_j|, the size of the directional derivatives.
template <std::size_t k, std::size_t m>
[[nodiscard]] std::array<real, k> row_scale(const std::array<std::array<real, m>, k>& B, const std::array<real, m>& x) {
  std::array<real, k> s{};
  for (std::size_t i = 0; i < k; ++i)
    for (std::size_t j = 0; j < m; ++j) s[i] = std::max(s[i], std::abs(B[i][j] * x[j]));
  return s;
}

/// max_ij |(A_ij - B_ij) x_j| / scale_i.
template <std::size_t k, std::size_t m>
[[nodiscard]] real jacobian_diff(const std::array<std::array<real, m>, k>& A,
                                 const std::array<std::array<real, m>, k>& B, const std::array<real, m>& x,
                                 const std::array<real, k>& scale) {
  real worst = 0;
  for (std::size_t i = 0; i < k; ++i)
    for (std::size_t j = 0; j < m; ++j)
      worst = std::max(worst, std::abs((A[i][j] - B[i][j]) * x[j]) / (scale[i] > 0 ? scale[i] : 1.0));
  return worst;
}
template <std::size_t k, std::size_t m>
[[nodiscard]] real jacobian_diff(const std::array<std::array<real, m>, k>& A,
                                 const std::array<std::array<real, m>, k>& B, const std::array<real, m>& x) {
  return jacobian_diff(A, B, x, row_scale(B, x));
}

/// Element coefficients U[c][b][a] of the degree-N interpolant of q(xi, tau) (m components).
template <std::size_t m, std::size_t N, class F>
[[nodiscard]] std::vector<real> interpolate_element(F&& f) {
  constexpr std::size_t nc = (N + 1) * (N + 1);
  std::vector<real> U(m * nc);
  const auto& x = cheb::cgl_nodes<N>();
  std::array<cheb::typed::nodal2<N, N>, m> v{};
  for (std::size_t j = 0; j <= N; ++j)
    for (std::size_t i = 0; i <= N; ++i) {
      const std::array<real, m> q = f(x[i], x[j]);
      for (std::size_t c = 0; c < m; ++c) v[c](i, j) = q[c];
    }
  for (std::size_t c = 0; c < m; ++c)
    cheb::typed::from_nodes(v[c]).store(std::span<real, nc>(U.data() + c * nc, nc));
  return U;
}

}  // namespace stdg::bn::test

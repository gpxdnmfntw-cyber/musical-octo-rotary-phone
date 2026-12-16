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

/// Relaxation input with the trace-liquid lock switched off explicitly (n >= 3 needs either
/// a declared tau_star or this option, D27); tests that exercise the lock set
/// lock_off = false and tau_star.
template <std::size_t n>
[[nodiscard]] relaxation<n> no_lock() {
  relaxation<n> r{};
  r.lock_off = n >= 3;
  return r;
}

inline law1 make_law1() { return law1(std::tuple{water}); }
inline law2 make_law2() { return law2(std::tuple{water, steam}); }
inline law3 make_law3() { return law3(std::tuple{water, steam, nitrogen()}, model_options{}, no_lock<3>()); }
inline law4 make_law4() { return law4(std::tuple{water, steam, nitrogen(), gas4}, model_options{}, no_lock<4>()); }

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
[[nodiscard]] primitive_data<n> random_state(rng& r, real spread = 1.0) {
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

/// Flux magnitudes for comparing fluctuations with zero: the D17 unknown magnitudes
/// A alpha_k rho_k (1, c_k, c_k^2) times the phase sound speed c_k; volume-fraction rows:
/// alpha_l times the largest signal speed.
template <std::size_t n>
[[nodiscard]] qvec<real, n> flux_magnitude(const state<real, n>& w) {
  qvec<real, n> U = unknown_magnitude(w);
  const real smax = max_speed(w);
  for (std::size_t l = 1; l < n; ++l) U[index_alpha(l)] *= smax;
  for (std::size_t k = 0; k < n; ++k)
    for (std::size_t j = 0; j < 3; ++j) U[index_u(n, k, j)] *= std::sqrt(w.ph[k].c2);
  return U;
}

/// max_i |v_i| / scale_i.
template <std::size_t m>
[[nodiscard]] real max_rel(const std::array<real, m>& v, const std::array<real, m>& scale) {
  real s = 0;
  for (std::size_t i = 0; i < m; ++i) s = std::max(s, std::abs(v[i]) / scale[i]);
  return s;
}

namespace detail_test {
inline void axpy(real a, real x, real& y) { y += a * x; }
template <std::size_t m>
void axpy(real a, const std::array<real, m>& x, std::array<real, m>& y) {
  for (std::size_t i = 0; i < m; ++i) y[i] += a * x[i];
}
}  // namespace detail_test

/// Composite Simpson rule on [a, b] with 2 * half intervals (reference quadrature of the
/// tests); f returns a real or an array of reals.
template <class F>
[[nodiscard]] auto simpson(F&& f, real a, real b, std::size_t half) {
  const real h = (b - a) / static_cast<real>(2 * half);
  auto sum = f(a);
  detail_test::axpy(1.0, f(b), sum);
  for (std::size_t i = 1; i < 2 * half; ++i)
    detail_test::axpy(i % 2 == 1 ? 4.0 : 2.0, f(a + h * static_cast<real>(i)), sum);
  decltype(sum) out{};
  detail_test::axpy(h / 3.0, sum, out);
  return out;
}

/// Solve M x = b by Gaussian elimination with partial pivoting (test-local dense solver).
template <std::size_t m>
[[nodiscard]] std::array<real, m> solve(std::array<std::array<real, m>, m> M, std::array<real, m> b) {
  for (std::size_t c = 0; c < m; ++c) {
    std::size_t piv = c;
    for (std::size_t i = c + 1; i < m; ++i)
      if (std::abs(M[i][c]) > std::abs(M[piv][c])) piv = i;
    std::swap(M[c], M[piv]);
    std::swap(b[c], b[piv]);
    for (std::size_t i = c + 1; i < m; ++i) {
      const real f = M[i][c] / M[c][c];
      for (std::size_t j = c; j < m; ++j) M[i][j] -= f * M[c][j];
      b[i] -= f * b[c];
    }
  }
  std::array<real, m> x{};
  for (std::size_t c = m; c-- > 0;) {
    real s = b[c];
    for (std::size_t j = c + 1; j < m; ++j) s -= M[c][j] * x[j];
    x[c] = s / M[c][c];
  }
  return x;
}

/// Density of a stiffened gas at (p, T).
[[nodiscard]] inline real density(const stiffened_gas& e, real p, real T) {
  return (p + e.p_inf) / ((e.gamma - 1) * e.cv * T);
}

/// The steam of the tests with its entropy constant chosen such that water and pure steam are
/// saturated (g_0 = g_1) at (p, T): fixes one point of the saturation line of the pair.
[[nodiscard]] inline stiffened_gas saturated_steam(real p, real T) {
  stiffened_gas st = steam;
  const real g0 = water.internal_energy(density(water, p, T), p) + p / density(water, p, T) -
                  T * water.caloric(density(water, p, T), water.internal_energy(density(water, p, T), p)).s;
  const real r1 = density(st, p, T), e1 = st.internal_energy(r1, p);
  const real g1 = e1 + p / r1 - T * st.caloric(r1, e1).s;
  st.s_ref -= (g0 - g1) / T;
  return st;
}

/// Newton tolerance of backward_euler on the scaled update. The scaled residual has a rounding
/// floor of about eps times the condition of the liquid pressure, (p + gamma p_inf)/p = 340
/// for the stiffened-gas water at 7 MPa, times the stiffness dt * rate; measured floor 4e-13.
inline constexpr real newton_tol = 1e-10;

/// One backward-Euler step q1 = q0 + dt S(q1) of the relaxation ODE by Newton's method with
/// the exact source Jacobian, started from the value of q1 on entry (continuation in dt: the
/// caller passes the solution of the previous, smaller dt); the step is halved while the
/// trial is inadmissible. Returns the
/// number of iterations, or -1 without convergence (full step with scaled update below
/// newton_tol; scaling: D17 magnitude of q0).
template <class Law>
int backward_euler(const Law& L, const std::array<real, Law::m>& q0, real A, real dt, std::array<real, Law::m>& q1) {
  constexpr std::size_t m = Law::m;
  const std::array<real, 2> a{A, 0.0};
  const auto U = L.unknown_magnitude(q0, a);
  for (int it = 1; it <= 100; ++it) {
    const auto S = L.source(q1, a);
    auto J = L.source_jacobian(q1, a);
    std::array<real, m> rhs{};
    for (std::size_t i = 0; i < m; ++i) {
      rhs[i] = -(q1[i] - q0[i] - dt * S[i]) / U[i];
      for (std::size_t j = 0; j < m; ++j) J[i][j] = ((i == j ? 1.0 : 0.0) - dt * J[i][j]) * U[j] / U[i];
    }
    const auto d = solve(J, rhs);
    real lam = 1;
    std::array<real, m> trial{};
    for (int h = 0; h < 50; ++h, lam *= 0.5) {
      for (std::size_t i = 0; i < m; ++i) trial[i] = q1[i] + lam * d[i] * U[i];
      if (L.admissible(trial, a)) break;
    }
    q1 = trial;
    if (lam == 1.0 && max_abs(d) <= newton_tol) return it;
  }
  return -1;
}

/// backward_euler with continuation in the step length: dt/4^8, ..., dt/4, dt, each solve
/// started from the previous solution. Returns the largest iteration count, or -1.
template <class Law>
int backward_euler_continued(const Law& L, const std::array<real, Law::m>& q0, real A, real dt,
                             std::array<real, Law::m>& q1) {
  q1 = q0;
  int most = 0;
  for (int j = 8; j >= 0; --j) {
    const int it = backward_euler(L, q0, A, dt / std::pow(4.0, j), q1);
    if (it < 0) return -1;
    most = std::max(most, it);
  }
  return most;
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

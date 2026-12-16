#pragma once
// Shared test problems and the run driver of the DG tests and of dg_study. Owner: WP L0-D.
//
// Problems are those of the Python prototype P0 (prototypes/python/stdg1d.py) so that the
// numbers can be compared at identical settings:
//   advection: u_t + u_x = 0 on [0,1), u0 = sin(2 pi x) + 0.3 cos(4 pi x), T = 1, a_max = 1;
//   burgers:   u_t + (u^2/2)_x = 0,    u0 = 0.5 + 0.25 sin(2 pi x),     T = 0.3, a_max = 0.75
//              (smooth up to the breaking time 1/(0.25 * 2 pi) = 0.64).
// Slab size: dt = T / ceil(T a_max / (cfl dx)) (<= nominal CFL), as in P0. For convergence
// studies pass K_ref (the coarsest mesh of the sequence): the slab count is then fixed on
// K_ref and scaled by K / K_ref, so that dt is exactly halved with dx.

#include <cmath>
#include <cstddef>
#include <functional>
#include <numbers>
#include <vector>

#include "stdg/dg/dg.hpp"

namespace stdg::dg::cases {

inline constexpr real pi = std::numbers::pi;

inline real adv_u0(real x) { return std::sin(2 * pi * x) + 0.3 * std::cos(4 * pi * x); }
inline real burgers_u0(real x) { return 0.5 + 0.25 * std::sin(2 * pi * x); }

/// Exact Burgers solution before shock formation: u = u0(x0), x = x0 + u0(x0) t (Newton).
inline real burgers_exact(real x, real t) {
  real x0 = x - burgers_u0(x) * t;
  for (int it = 0; it < 100; ++it) {
    const real g = x0 + burgers_u0(x0) * t - x;
    const real gp = 1 + 0.25 * 2 * pi * std::cos(2 * pi * x0) * t;
    const real d = g / gp;
    x0 -= d;
    if (std::abs(d) < 1e-16) break;
  }
  return burgers_u0(x0);
}

inline real adv_exact(real x, real t) { return adv_u0(x - t); }

enum class Init { interpolate, project };

struct Problem {
  std::function<real(real)> u0;
  std::function<real(real, real)> exact;
  real T = 1;
  real amax = 1;
};

inline Problem advection() { return {adv_u0, adv_exact, 1.0, 1.0}; }
inline Problem burgers() { return {burgers_u0, burgers_exact, 0.3, 0.75}; }

struct RunResult {
  index_t K = 0;
  index_t nsteps = 0;
  real dt = 0;
  real err = 0;          ///< L2 error at T
  real err_st = 0;       ///< space-time L2 error over [0,T]
  real err_downwind = 0; ///< RMS error of u_h(x_{i+1/2}^-) (downwind face values) at T
  real err_mean = 0;     ///< RMS error of the element means at T
  real mass_drift = 0;   ///< |mass(T) - mass(0)|
  MarchStats stats;
};

inline index_t num_slabs(const Problem& p, index_t K, real cfl, index_t K_ref = 0) {
  if (K_ref <= 0) K_ref = K;
  const real dx = 1.0 / static_cast<real>(K_ref);
  return static_cast<index_t>(std::ceil(p.T * p.amax / (cfl * dx) - 1e-12)) * (K / K_ref);
}

/// Run the problem to T. `space_time` enables the (more expensive) space-time error.
/// With fixed_slabs > 0 the slab size is exactly dt = cfl dx / a_max and that many slabs
/// are taken (end time fixed_slabs * dt instead of T; iteration-count studies).
template <class Law, std::size_t N>
RunResult run(solver::Context& ctx, const Law& law, const Problem& p, index_t K, real cfl,
              SlabOptions so = {}, MarchOptions mo = {}, Init init = Init::project,
              bool space_time = false, index_t fixed_slabs = 0, index_t K_ref = 0) {
  ScalarSlab<Law, N> s(law, PeriodicMesh{K, 1.0, 0.0}, so);
  if (init == Init::project)
    s.set_initial_project(p.u0);
  else
    s.set_initial_interpolate(p.u0);
  const real m0 = s.mass();
  RunResult r;
  r.K = K;
  if (fixed_slabs > 0) {
    r.nsteps = fixed_slabs;
    r.dt = cfl / (static_cast<real>(K) * p.amax);
  } else {
    r.nsteps = num_slabs(p, K, cfl, K_ref);
    r.dt = p.T / static_cast<real>(r.nsteps);
  }
  real st_sq = 0;
  std::function<void(std::span<const real>)> cb;
  if (space_time) cb = [&](std::span<const real> U) { st_sq += s.slab_l2_error_sq(U, p.exact); };
  r.stats = march(ctx, s, r.nsteps, r.dt, mo, cb);
  const real T = s.time();
  r.err = s.l2_error([&](real x) { return p.exact(x, T); });
  r.err_st = std::sqrt(st_sq);
  r.mass_drift = std::abs(s.mass() - m0);
  // Downwind values and element means.
  constexpr std::size_t Q = 48;
  const auto& xq = cheb::cgl_nodes<Q>();
  const auto& W = cheb::values_to_coeffs_matrix<Q>();
  constexpr auto I = cheb::integral_weights<Q + 1>();
  constexpr auto Ih = cheb::integral_weights<N + 1>();
  real sd = 0, sm = 0;
  for (index_t e = 0; e < K; ++e) {
    const auto tr = s.trace(e);
    real up = 0, mh = 0;
    for (std::size_t a = 0; a <= N; ++a) {
      up += tr[a];
      mh += 0.5 * Ih[a] * tr[a];
    }
    const real xr = s.mesh().x(e, 1.0);
    const real d = up - p.exact(xr, T);
    sd += d * d;
    std::array<real, Q + 1> v{};
    for (std::size_t k = 0; k <= Q; ++k) v[k] = p.exact(s.mesh().x(e, xq[k]), T);
    const auto c = cheb::matvec(W, v);
    real me = 0;
    for (std::size_t k = 0; k <= Q; ++k) me += 0.5 * I[k] * c[k];
    sm += (mh - me) * (mh - me);
  }
  r.err_downwind = std::sqrt(sd / static_cast<real>(K));
  r.err_mean = std::sqrt(sm / static_cast<real>(K));
  return r;
}

inline real order(real e_coarse, real e_fine, real ratio = 2) {
  return std::log(e_coarse / e_fine) / std::log(ratio);
}

}  // namespace stdg::dg::cases

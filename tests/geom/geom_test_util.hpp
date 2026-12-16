#pragma once
// Shared helpers for the geometry tests: analytic curves and error measurement.

#include <cmath>
#include <cstdio>
#include <functional>
#include <numbers>
#include <random>
#include <vector>

#include "stdg/geom/geom.hpp"

namespace stdg::geom::testing {

constexpr real kPi = std::numbers::pi_v<real>;

/// Analytic reference curve parametrised by arc length.
struct Reference {
  real length;
  std::function<Vec3(real)> x;      // position(s)
  std::function<Vec3(real)> t;      // unit tangent(s)
  std::function<real(real)> kappa;  // curvature(s)
};

/// Points sampled at the given arc-length positions.
inline std::vector<Vec3> sample_points(const Reference& r, const std::vector<real>& s) {
  std::vector<Vec3> p;
  p.reserve(s.size());
  for (real v : s) p.push_back(r.x(v));
  return p;
}

/// n+1 positions on [0, L]: uniform, or with deterministic relative jitter in (0,1).
inline std::vector<real> positions(real L, std::size_t n, real jitter = 0.0, unsigned seed = 7) {
  std::mt19937_64 rng(seed);
  std::uniform_real_distribution<real> u(-0.5, 0.5);
  std::vector<real> s(n + 1);
  for (std::size_t i = 0; i <= n; ++i) {
    const real base = L * static_cast<real>(i) / static_cast<real>(n);
    const real dj = (i == 0 || i == n) ? 0.0 : jitter * u(rng) * L / static_cast<real>(n);
    s[i] = base + dj;
  }
  return s;
}

struct Errors {
  real length = 0;  ///< |L_fit - L_ref| / L_ref
  real pos = 0;     ///< max |x_fit(s) - x_ref(s)|
  real tan = 0;     ///< max |t_fit - t_ref|
  real kappa = 0;   ///< max |kappa_fit - kappa_ref|
};

/// Compare against the reference on a fine grid, skipping `margin` of the length around
/// every position in `skip` (corners, where one-sided data differ).
inline Errors measure(const Centerline& cl, const Reference& r, std::size_t nsamp = 2001) {
  Errors e;
  e.length = std::abs(cl.length() - r.length) / r.length;
  for (std::size_t k = 0; k < nsamp; ++k) {
    const real s = r.length * static_cast<real>(k) / static_cast<real>(nsamp - 1);
    const Sample q = cl.sample(std::min(s, cl.length()));
    const Vec3 xr = r.x(s), tr = r.t(s);
    real dx = 0, dt = 0;
    for (std::size_t c = 0; c < 3; ++c) {
      dx += (q.x[c] - xr[c]) * (q.x[c] - xr[c]);
      dt += (q.t[c] - tr[c]) * (q.t[c] - tr[c]);
    }
    e.pos = std::max(e.pos, std::sqrt(dx));
    e.tan = std::max(e.tan, std::sqrt(dt));
    e.kappa = std::max(e.kappa, std::abs(q.kappa - r.kappa(s)));
  }
  return e;
}

inline Reference helix(real R, real b, real turns) {
  const real c = std::sqrt(R * R + b * b);
  const real L = 2.0 * kPi * turns * c;
  return {L,
          [=](real s) { const real th = s / c; return Vec3{R * std::cos(th), R * std::sin(th), b * th}; },
          [=](real s) {
            const real th = s / c;
            return Vec3{-R * std::sin(th) / c, R * std::cos(th) / c, b / c};
          },
          [=](real) { return R / (c * c); }};
}

/// Vertical down-leg, semicircular bottom (radius R, in the x-z plane), vertical up-leg.
/// Down leg of length H from z=0 to z=-H at x=0, semicircle to x=2R, up-leg back to z=0.
inline Reference utube(real H, real R) {
  const real arc = kPi * R;
  const real L = 2.0 * H + arc;
  return {L,
          [=](real s) {
            if (s <= H) return Vec3{0.0, 0.0, -s};
            if (s <= H + arc) {
              const real th = (s - H) / R;  // 0..pi
              return Vec3{R - R * std::cos(th), 0.0, -H - R * std::sin(th)};
            }
            return Vec3{2.0 * R, 0.0, -H + (s - H - arc)};
          },
          [=](real s) {
            if (s <= H) return Vec3{0.0, 0.0, -1.0};
            if (s <= H + arc) {
              const real th = (s - H) / R;
              return Vec3{std::sin(th), 0.0, -std::cos(th)};
            }
            return Vec3{0.0, 0.0, 1.0};
          },
          [=](real s) { return (s > H && s < H + arc) ? 1.0 / R : 0.0; }};
}

}  // namespace stdg::geom::testing

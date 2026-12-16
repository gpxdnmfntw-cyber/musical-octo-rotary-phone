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


/// Straight leg along +x (length Ll), quarter circle of radius R turning towards +y in the
/// x-y plane, straight leg along +y (length Lr). Tangent-continuous, curvature jumps.
inline Reference bend(real Ll, real R, real Lr) {
  const real arc = 0.5 * kPi * R;
  const real L = Ll + arc + Lr;
  return {L,
          [=](real s) {
            if (s <= Ll) return Vec3{s, 0.0, 0.0};
            if (s <= Ll + arc) {
              const real th = (s - Ll) / R;
              return Vec3{Ll + R * std::sin(th), R - R * std::cos(th), 0.0};
            }
            return Vec3{Ll + R, R + (s - Ll - arc), 0.0};
          },
          [=](real s) {
            if (s <= Ll) return Vec3{1.0, 0.0, 0.0};
            if (s <= Ll + arc) {
              const real th = (s - Ll) / R;
              return Vec3{std::cos(th), std::sin(th), 0.0};
            }
            return Vec3{0.0, 1.0, 0.0};
          },
          [=](real s) { return (s > Ll && s < Ll + arc) ? 1.0 / R : 0.0; }};
}

/// Arc-length positions with spacing about h that include all `knots` (ascending, first 0,
/// last L). `knot_index` receives the index of every interior knot in the returned vector.
inline std::vector<real> positions_with_knots(const std::vector<real>& knots, real h,
                                              std::vector<std::size_t>* knot_index = nullptr) {
  std::vector<real> s{knots.front()};
  for (std::size_t k = 0; k + 1 < knots.size(); ++k) {
    const real a = knots[k], b = knots[k + 1];
    const auto n = static_cast<std::size_t>(std::max(1.0, std::ceil((b - a) / h)));
    for (std::size_t i = 1; i <= n; ++i) s.push_back(i == n ? b : a + (b - a) * static_cast<real>(i) / static_cast<real>(n));
    if (knot_index != nullptr && k + 2 < knots.size()) knot_index->push_back(s.size() - 1);
  }
  return s;
}

/// Standard-normal noise added to every coordinate with deterministic seed.
inline std::vector<Vec3> add_noise(std::vector<Vec3> p, real sigma, unsigned seed = 99) {
  std::mt19937_64 rng(seed);
  std::normal_distribution<real> n(0.0, sigma);
  for (auto& v : p)
    for (auto& c : v) c += n(rng);
  return p;
}


/// Distance from x to the reference curve: coarse scan, then golden-section refinement.
inline real distance_to(const Reference& r, const Vec3& x, std::size_t nscan = 4000) {
  auto d = [&](real s) {
    const Vec3 p = r.x(s);
    return norm({p[0] - x[0], p[1] - x[1], p[2] - x[2]});
  };
  const real ds = r.length / static_cast<real>(nscan);
  std::size_t kbest = 0;
  real best = 1e300;
  for (std::size_t k = 0; k <= nscan; ++k) {
    const real v = d(ds * static_cast<real>(k));
    if (v < best) {
      best = v;
      kbest = k;
    }
  }
  real a = std::max(0.0, ds * (static_cast<real>(kbest) - 1.0));
  real b = std::min(r.length, ds * (static_cast<real>(kbest) + 1.0));
  const real phi = 0.5 * (std::sqrt(5.0) - 1.0);
  for (int it = 0; it < 60; ++it) {
    const real c = b - phi * (b - a), e = a + phi * (b - a);
    if (d(c) < d(e)) b = e; else a = c;
  }
  return std::min(best, d(0.5 * (a + b)));
}

}  // namespace stdg::geom::testing

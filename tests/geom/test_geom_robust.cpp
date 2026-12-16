// Robustness regressions from the independent review of PR #27: default options on noisy
// and dense data, sparse data, closed loops, curvature jumps between samples, mesh
// alignment, rank checks.

#include <algorithm>
#include <cmath>

#include "geom_test_util.hpp"
#include "stdg/geom/detail.hpp"
#include "test_util.hpp"

using stdg::real;
using namespace stdg::geom;
using namespace stdg::geom::testing;

namespace {
Reference line5() {
  return {5.0, [](real s) { return Vec3{s, 0.0, 0.0}; }, [](real) { return Vec3{1, 0, 0}; },
          [](real) { return 0.0; }};
}
}  // namespace

// B1: with DEFAULT corner options, noisy dense data must not turn into a polyline.
STDG_TEST(noisy_dense_data_default_options_has_no_false_corners) {
  struct Case {
    const char* name;
    Reference ref;
    real h;
  };
  const std::vector<Case> cases = {{"straight", line5(), 0.002},
                                   {"straight", line5(), 0.01},
                                   {"helix", helix(1.0, 0.3, 1.0), 0.005},
                                   {"bend", bend(1.0, 0.8, 1.2), 0.004}};
  std::printf("  noisy data, default options (tol = 6 sigma): corners, patches, |dL|/L\n");
  for (const auto& c : cases) {
    for (real sigma : {1e-4, 1e-3}) {
      const auto n = static_cast<std::size_t>(c.ref.length / c.h);
      const auto pts = add_noise(sample_points(c.ref, positions(c.ref.length, n)), sigma);
      FitOptions o;
      o.tol = 6.0 * sigma;
      const Centerline cl = Centerline::fit(pts, o);
      const real dl = std::abs(cl.length() - c.ref.length) / c.ref.length;
      std::printf("  %-8s h=%.3f sigma=%.0e: corners %zu patches %zu |dL|/L %.2e suspicious %d\n",
                  c.name, c.h, sigma, cl.report().corner_indices.size(), cl.num_patches(), dl,
                  cl.report().suspicious_corners);
      STDG_CHECK(cl.report().corner_indices.empty());
      STDG_CHECK(!cl.report().suspicious_corners);
      // a polyline through the noise would be longer by ~ sigma^2/h per chord (47% in
      // the reviewed case); the smooth fit keeps the length within the tolerance scale
      STDG_CHECK(dl < 2.0 * o.tol / c.ref.length + 1e-3);
    }
  }
}

STDG_TEST(report_flags_excess_corners) {
  // an explicit zig-zag: many genuine corners are reported as suspicious
  std::vector<Vec3> zz;
  for (int k = 0; k < 40; ++k) zz.push_back({0.1 * k, (k % 2) ? 0.1 : 0.0, 0.0});
  const Centerline cl = Centerline::fit(zz);
  STDG_CHECK(cl.report().corner_indices.size() > 10);
  STDG_CHECK(cl.report().suspicious_corners);
}

// Sparse design data: a quarter circle given by 3 points must stay a smooth bend.
STDG_TEST(sparse_three_point_bend_is_not_a_corner) {
  const real R = 1.0;
  const std::vector<Vec3> pts = {{R, 0, 0}, {R * std::cos(kPi / 4), R * std::sin(kPi / 4), 0}, {0, R, 0}};
  const real L = 0.5 * kPi * R;
  for (int mode = 0; mode < 2; ++mode) {
    FitOptions o;
    o.interpolate = (mode == 1);  // default: LS requested, falls back to interpolation
    const Centerline cl = Centerline::fit(pts, o);
    const Sample mid = cl.sample(0.5 * cl.length());
    std::printf("  3-point bend mode %d: corners %zu sparse %zu |dL|/L %.2e kappa(mid) %.3f\n", mode,
                cl.report().corner_indices.size(), cl.report().sparse_segments,
                std::abs(cl.length() - L) / L, mid.kappa);
    STDG_CHECK(cl.report().corner_indices.empty());
    STDG_CHECK(cl.corner_arclengths().empty());
    if (mode == 0) STDG_CHECK(cl.report().sparse_segments == 1);
    // a parabola through 3 points of a circle: length within 1% (measured 0.53%), curvature near 1/R
    STDG_CHECK(std::abs(cl.length() - L) / L < 1e-2);
    STDG_CHECK(std::abs(mid.kappa - 1.0 / R) < 0.2);
  }
  // an explicit corner is still honoured
  FitOptions o;
  o.interpolate = true;
  o.corners = {1};
  const Centerline cc = Centerline::fit(pts, o);
  STDG_CHECK(cc.corner_arclengths().size() == 1);
}

// Closed loop: racetrack of two straights (length Ls) and two half circles (radius R); the
// seam lies in the middle of the first straight, and the junctions fall between samples.
STDG_TEST(closed_racetrack_loop) {
  const real Ls = 2.0, R = 0.5;
  const real arc = kPi * R, L = 2.0 * Ls + 2.0 * arc;
  // analytic position by arclength u from the START of the first straight (u = 0)
  auto pos = [&](real u) {
    u = std::fmod(u, L);
    if (u < Ls) return Vec3{u, 0.0, 0.0};
    if (u < Ls + arc) {
      const real th = (u - Ls) / R;
      return Vec3{Ls + R * std::sin(th), R - R * std::cos(th), 0.0};
    }
    if (u < 2 * Ls + arc) return Vec3{Ls - (u - Ls - arc), 2 * R, 0.0};
    const real th = (u - 2 * Ls - arc) / R;
    return Vec3{-R * std::sin(th), R + R * std::cos(th), 0.0};
  };
  auto tan_at = [&](real u) {
    u = std::fmod(u, L);
    if (u < Ls) return Vec3{1, 0, 0};
    if (u < Ls + arc) { const real th = (u - Ls) / R; return Vec3{std::cos(th), std::sin(th), 0.0}; }
    if (u < 2 * Ls + arc) return Vec3{-1, 0, 0};
    const real th = (u - 2 * Ls - arc) / R;
    return Vec3{-std::cos(th), -std::sin(th), 0.0};
  };
  // seam at u0 = Ls/2 (middle of the first straight): rotate the starting point
  const real u0 = 0.5 * Ls;
  const std::size_t n = 600;
  std::vector<Vec3> pts;
  for (std::size_t k = 0; k <= n; ++k) pts.push_back(pos(u0 + L * static_cast<real>(k) / n));
  pts.back() = pts.front();
  // junctions between samples (straight/arc): positions along the polyline from the seam
  const std::vector<real> junctions = {Ls - u0, Ls + arc - u0, 2 * Ls + arc - u0, L - u0};
  for (bool closed : {false, true}) {
    FitOptions o;
    o.tol = 1e-7;
    o.closed = closed;
    o.break_positions = junctions;
    const Centerline cl = Centerline::fit(pts, o);
    real perr = 0, terr = 0;
    for (int k = 0; k <= 4000; ++k) {
      const real s = cl.length() * k / 4000.0;
      const Sample q = cl.sample(s);
      const Vec3 xr = pos(u0 + s), tr = tan_at(u0 + s);
      perr = std::max(perr, norm({q.x[0] - xr[0], q.x[1] - xr[1], q.x[2] - xr[2]}));
      terr = std::max(terr, norm({q.t[0] - tr[0], q.t[1] - tr[1], q.t[2] - tr[2]}));
    }
    const Sample l = cl.sample(cl.length(), Side::left), r = cl.sample(0.0, Side::right);
    const real tj = norm({l.t[0] - r.t[0], l.t[1] - r.t[1], l.t[2] - r.t[2]});
    std::printf("  racetrack closed=%d: patches %zu |dL| %.2e pos %.2e seam tangent jump %.2e (report %.2e) "
                "seam kappa jump %.2e\n", closed, cl.num_patches(), std::abs(cl.length() - L), perr, tj,
                cl.report().seam_tangent_jump, cl.report().seam_curvature_jump);
    STDG_CHECK(std::abs(cl.length() - L) < 1e-6);
    STDG_CHECK(perr < 1e-6);
    if (closed) {
      STDG_CHECK(cl.closed());
      STDG_CHECK(tj < 1e-9);
      STDG_CHECK_CLOSE(cl.report().seam_tangent_jump, tj, 1e-14);
      STDG_CHECK(norm({l.x[0] - r.x[0], l.x[1] - r.x[1], l.x[2] - r.x[2]}) < 1e-12);
      STDG_CHECK_CLOSE(cl.wrap(cl.length() + 0.25), 0.25, 1e-12);
      // mesh across the seam: the last node of the last element and the first node of the
      // first element coincide with equal tangents
      const auto brk = aligned_breakpoints(cl, 0.4);
      const MeshGeometry m = map_to_mesh(cl, brk, 4, Vec3{0, 0, -9.81});
      const std::size_t last = m.index(m.num_elements - 1, m.nodes - 1), first = 0;
      for (std::size_t c = 0; c < 3; ++c) {
        STDG_CHECK_CLOSE(m.x[last][c], m.x[first][c], 1e-12);
        STDG_CHECK_CLOSE(m.t[last][c], m.t[first][c], 1e-9);
      }
      STDG_CHECK(terr < 3e-5);  // measured 1.1e-5 (curvature jumps are C1 kinks of the data)
    }
    std::printf("  tangent error %.2e\n", terr);
  }
}

// Curvature junction between samples (straight - bend - straight, R = 0.8, h = 0.04).
STDG_TEST(curvature_jump_between_samples) {
  const real R = 0.8, Ll = 1.0 + 0.0173, Lr = 1.2;  // junction lengths not multiples of h
  const Reference b = bend(Ll, R, Lr);
  const real h = 0.04, arc = 0.5 * kPi * R;
  const auto pts = sample_points(b, positions(b.length, static_cast<std::size_t>(b.length / h)));
  std::printf("  bend, junctions between samples: tol, break_positions, patches, curvature error, misfit, suspect\n");
  for (real tol : {1e-3, 1e-5, 1e-7}) {
    for (bool use : {false, true}) {
      FitOptions o;
      o.tol = tol;
      if (use) o.break_positions = {Ll, Ll + arc};
      const Centerline cl = Centerline::fit(pts, o);
      real kerr = 0;
      for (int k = 1; k < 800; ++k) {
        const real s = cl.length() * k / 800.0;
        // skip +-1.5 h around the junctions where the exact kappa jumps
        if (std::abs(s - Ll) < 1.5 * h || std::abs(s - Ll - arc) < 1.5 * h) continue;
        kerr = std::max(kerr, std::abs(cl.curvature(s) - b.kappa(s * b.length / cl.length())));
      }
      std::printf("  tol %.0e breaks %d: patches %zu kappa err %.2e misfit %.2f suspect %d over_tol %zu\n",
                  tol, use, cl.num_patches(), kerr, cl.report().curvature_misfit,
                  cl.report().curvature_suspect, cl.report().patches_over_tol);
      if (use) {
        // with the junctions given, curvature is resolved: error bounded by a modest
        // multiple of the measured values (tol 1e-3: 0.11; 1e-5: 2e-3; 1e-7: 1e-4)
        STDG_CHECK(kerr < (tol > 1e-4 ? 0.4 : tol > 1e-6 ? 8e-3 : 5e-4));
        STDG_CHECK(!cl.report().curvature_suspect);
        STDG_CHECK(cl.forced_break_arclengths().size() == 2);
      } else if (tol >= 1e-3) {
        // loose tolerance without breaks: position tol is met, curvature is wrong, and
        // the report says so
        STDG_CHECK(cl.report().patches_over_tol == 0);
        STDG_CHECK(kerr > 0.2);
        STDG_CHECK(cl.report().curvature_suspect);
      }
    }
  }
}

STDG_TEST(mesh_alignment_honours_forced_and_patch_breaks) {
  const real R = 0.8, Ll = 1.0173, Lr = 1.2, arc = 0.5 * kPi * R;
  const Reference b = bend(Ll, R, Lr);
  const auto pts = sample_points(b, positions(b.length, 120));
  FitOptions o;
  o.tol = 1e-7;
  o.break_positions = {Ll, Ll + arc};
  const Centerline cl = Centerline::fit(pts, o);
  STDG_CHECK(cl.corner_arclengths().empty());
  const auto has = [](const std::vector<real>& v, real x) {
    return std::any_of(v.begin(), v.end(), [&](real y) { return std::abs(y - x) < 1e-9; });
  };
  for (real f : cl.forced_break_arclengths()) {
    STDG_CHECK(has(aligned_breakpoints(cl, 0.5, Align::forced), f));
    STDG_CHECK(has(aligned_breakpoints(cl, 0.5, Align::patches), f));
    STDG_CHECK(!has(aligned_breakpoints(cl, 0.5, Align::corners), f));
  }
  const auto& pe = cl.patch_arclengths();
  for (std::size_t k = 1; k + 1 < pe.size(); ++k)
    STDG_CHECK(has(aligned_breakpoints(cl, 0.5), pe[k]));
  STDG_CHECK_CLOSE(cl.forced_break_arclengths()[0], Ll, 1e-6);
  STDG_CHECK_CLOSE(cl.forced_break_arclengths()[1], Ll + arc, 1e-6);
}

STDG_TEST(elevation_follows_gravity_vector) {
  const Reference h = helix(1.0, 0.3, 0.5);
  const Centerline cl = Centerline::fit(sample_points(h, positions(h.length, 100)));
  const Vec3 gz{0, 0, -9.81}, gx{-3.0, 0.0, -4.0};
  for (real f : {0.0, 0.3, 0.9}) {
    const Sample q = cl.sample(f * cl.length());
    STDG_CHECK_CLOSE(q.elevation(gz), q.x[2], 1e-14);
    STDG_CHECK_CLOSE(q.elevation(), q.elevation(gz), 1e-14);
    STDG_CHECK_CLOSE(q.elevation(gx), (3.0 * q.x[0] + 4.0 * q.x[2]) / 5.0, 1e-14);  // -g.x/|g|
    // elevation rate along s equals -g.t/|g|
    const real hh = 1e-6 * cl.length();
    const real s = f * cl.length() * 0.999 + 1e-3;
    const real de = (cl.elevation(s + hh, gx) - cl.elevation(s - hh, gx)) / (2 * hh);
    STDG_CHECK_CLOSE(de, -cl.g_dot_t(s, gx) / norm(gx), 1e-7);
  }
}

STDG_TEST(rank_deficiency_is_detected) {
  using namespace stdg::geom::detail;
  // duplicated constraint rows: C has rank 1 < 2
  Dense A(6, 3), C(2, 3);
  for (std::size_t i = 0; i < 6; ++i)
    for (std::size_t j = 0; j < 3; ++j) A(i, j) = std::cos(0.7 * real(i * (j + 1)));
  for (std::size_t j = 0; j < 3; ++j) C(0, j) = C(1, j) = 1.0 + real(j);
  const auto r = constrained_lsq(A, C, {std::vector<real>(6, 1.0)}, {std::vector<real>{1.0, 1.0}});
  STDG_CHECK(r.singular);
  for (real v : r.c[0]) STDG_CHECK(v == 0.0);  // no division by the vanishing R_ii
  // a duplicated column in A (null-space part): rank deficient LS
  Dense A2(6, 3);
  for (std::size_t i = 0; i < 6; ++i) A2(i, 0) = A2(i, 1) = A2(i, 2) = real(i);
  Dense C0(0, 3);
  const auto r2 = constrained_lsq(A2, C0, {std::vector<real>(6, 1.0)}, {std::vector<real>{}});
  STDG_CHECK(r2.singular);
}

STDG_TEST(closed_loop_requires_coincident_ends) {
  std::vector<Vec3> p;
  for (int k = 0; k < 20; ++k) p.push_back({std::cos(0.3 * k), std::sin(0.3 * k), 0});
  FitOptions o;
  o.closed = true;
  bool threw = false;
  try { (void)Centerline::fit(p, o); } catch (const stdg::contract_violation&) { threw = true; }
  STDG_CHECK(threw);
}

int main() { return stdg::test::run_all(); }

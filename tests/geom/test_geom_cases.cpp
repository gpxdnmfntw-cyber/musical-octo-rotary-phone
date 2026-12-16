// Acceptance cases of issue #3: helix, straight pipe (see test_geom_centerline), circular
// bend, U-tube, noisy points, corners, mesh mapping. Errors versus tolerance/degree are
// printed; the assertions use bounds justified in the comments.

#include <algorithm>
#include <cmath>

#include "geom_test_util.hpp"
#include "test_util.hpp"

using stdg::real;
using namespace stdg::geom;
using namespace stdg::geom::testing;

namespace {

/// Markov (1892) inequality for a degree-n polynomial on a patch of parameter length l:
/// |p'| <= n^2 (2/l) |p|_inf and |p''| <= n^2 (n^2-1)/3 (2/l)^2 |p|_inf.
real markov1(int n, real l, real eps) { return real(n) * n * 2.0 / l * eps; }
real markov2(int n, real l, real eps) {
  return real(n) * n * (real(n) * n - 1.0) / 3.0 * 4.0 / (l * l) * eps;
}

real min_patch_len(const Centerline& cl) {
  real m = 1e300;
  for (const auto& p : cl.patches()) m = std::min(m, p.sigma1 - p.sigma0);
  return m;
}

}  // namespace

STDG_TEST(helix_error_vs_tolerance) {
  const Reference h = helix(1.0, 0.3, 2.0);  // analytic: L = 4 pi sqrt(1.09), kappa = 1/1.09
  STDG_CHECK_CLOSE(h.length, 4.0 * kPi * std::sqrt(1.09), 1e-14);
  std::printf("  helix, 200 points, 60%% spacing jitter, max_degree 12\n");
  std::printf("  %-8s %-8s %-4s %-10s %-10s %-10s %-10s %-10s\n", "tol", "patches", "deg",
              "residual", "|dL|", "pos", "tangent", "curvature");
  for (real tol : {1e-3, 1e-5, 1e-7, 1e-9}) {
    const auto pts = sample_points(h, positions(h.length, 200, 0.6));
    FitOptions o;
    o.tol = tol;
    const Centerline cl = Centerline::fit(pts, o);
    const Errors e = measure(cl, h);
    std::printf("  %-8.0e %-8zu %-4d %-10.2e %-10.2e %-10.2e %-10.2e %-10.2e\n", tol,
                cl.num_patches(), cl.report().max_degree_used, cl.report().max_residual,
                e.length * h.length, e.pos, e.tan, e.kappa);
    STDG_CHECK(cl.report().patches_over_tol == 0);
    STDG_CHECK(cl.report().max_residual <= tol);
    // The fit controls the distance at the data points; between points the error of a
    // smooth fit of exact data stays within a small factor of it (measured <= 1.6).
    const real eps = 3.0 * tol;
    STDG_CHECK(e.pos <= eps);
    STDG_CHECK(e.length * h.length <= eps);  // absolute length error <= position error scale
    const int n = cl.report().max_degree_used;
    const real l = min_patch_len(cl);
    STDG_CHECK(e.tan <= markov1(n, l, eps));
    STDG_CHECK(e.kappa <= markov2(n, l, eps));
  }
}

STDG_TEST(helix_error_vs_degree) {
  const Reference h = helix(1.0, 0.3, 2.0);
  const real tol = 1e-6;
  std::printf("  helix, tol 1e-6, 400 uniform points, c1 off/on\n");
  std::printf("  %-4s %-3s %-8s %-10s %-10s %-10s %-10s\n", "deg", "c1", "patches", "|dL|", "pos",
              "tangent", "curvature");
  for (int deg : {3, 4, 6, 8, 12}) {
    for (bool c1 : {false, true}) {
      const auto pts = sample_points(h, positions(h.length, 400));
      FitOptions o;
      o.tol = tol;
      o.max_degree = deg;
      o.c1 = c1;
      const Centerline cl = Centerline::fit(pts, o);
      const Errors e = measure(cl, h);
      std::printf("  %-4d %-3d %-8zu %-10.2e %-10.2e %-10.2e %-10.2e (over tol: %zu)\n", deg,
                  c1, cl.num_patches(), e.length * h.length, e.pos, e.tan, e.kappa,
                  cl.report().patches_over_tol);
      // Compared with the residual actually achieved at the data points (equal to tol
      // unless the degree/oversampling limits make tol unreachable, e.g. cubics: see
      // "over tol"), the between-point error stays within a small factor (measured <= 4).
      const real eps = 4.0 * std::max(tol, cl.report().max_residual);
      STDG_CHECK(e.pos <= eps);
      STDG_CHECK(e.length * h.length <= eps);
      STDG_CHECK(e.kappa <= markov2(deg, min_patch_len(cl), eps));
      if (deg >= 4) STDG_CHECK(cl.report().patches_over_tol == 0);
    }
  }
}

STDG_TEST(circular_bend_curvature) {
  const real R = 0.8, Ll = 1.0, Lr = 1.2;
  const Reference b = bend(Ll, R, Lr);
  const std::vector<real> knots{0.0, Ll, Ll + 0.5 * kPi * R, b.length};
  std::vector<std::size_t> kidx;
  const auto sp = positions_with_knots(knots, 0.04, &kidx);
  const auto pts = sample_points(b, sp);
  STDG_CHECK(kidx.size() == 2);
  std::printf("  bend R=%.1f: tol, breaks, patches, max |kappa-1/R| in bend, max kappa on legs\n", R);
  for (real tol : {1e-5, 1e-7, 1e-9}) {
    for (bool use_breaks : {false, true}) {
      FitOptions o;
      o.tol = tol;
      o.c1 = true;
      if (use_breaks) o.breaks = kidx;
      const Centerline cl = Centerline::fit(pts, o);
      const Errors e = measure(cl, b);
      real kb = 0, kl = 0;
      for (int k = 1; k < 400; ++k) {
        const real s = b.length * k / 400.0;
        const bool in_bend = s > Ll && s < Ll + 0.5 * kPi * R;
        const real kap = cl.curvature(s);
        if (in_bend) kb = std::max(kb, std::abs(kap - 1.0 / R));
        else kl = std::max(kl, kap);
      }
      std::printf("  tol %.0e breaks %d patches %zu over_tol %zu: bend %.2e, legs %.2e, pos %.2e, |dL| %.2e\n",
                  tol, use_breaks, cl.num_patches(), cl.report().patches_over_tol, kb, kl, e.pos,
                  e.length * b.length);
      if (use_breaks) {
        STDG_CHECK(cl.report().max_residual <= 2.0 * tol);
        STDG_CHECK(e.pos <= 4.0 * tol);
        STDG_CHECK(kb <= markov2(cl.report().max_degree_used, min_patch_len(cl), 4.0 * tol));
        STDG_CHECK(kl <= markov2(cl.report().max_degree_used, min_patch_len(cl), 4.0 * tol));
        STDG_CHECK(std::abs(cl.length() - b.length) <= 4.0 * tol);
      }
    }
  }
}

STDG_TEST(u_tube_gravity_projection) {
  const real H = 2.0, R = 0.25, g0 = 9.81;
  const Reference u = utube(H, R);
  const Vec3 g{0.0, 0.0, -g0};
  const std::vector<real> knots{0.0, H, H + kPi * R, u.length};
  std::vector<std::size_t> kidx;
  const auto pts = sample_points(u, positions_with_knots(knots, 0.03, &kidx));
  FitOptions o;
  o.tol = 1e-8;
  o.c1 = true;
  o.breaks = kidx;
  const Centerline cl = Centerline::fit(pts, o);
  STDG_CHECK_CLOSE(cl.length(), u.length, 1e-7);
  real worst_down = 0, worst_up = 0, worst_arc = 0;
  for (int k = 1; k < 100; ++k) {
    const real f = k / 100.0;
    // vertical legs: t = -z (down) / +z (up); g.t = +g / -g (|g| = 9.81)
    worst_down = std::max(worst_down, std::abs(cl.g_dot_t(f * H * 0.999, g) - g0));
    worst_up = std::max(worst_up, std::abs(cl.g_dot_t(H + kPi * R + f * H, g) + g0));
    const real s = H + kPi * R * f;
    const real th = (s - H) / R;
    worst_arc = std::max(worst_arc, std::abs(cl.g_dot_t(s, g) - g0 * std::cos(th)));
  }
  std::printf("  U-tube: |g.t -/+ g| down %.2e, up %.2e, arc vs analytic %.2e\n", worst_down, worst_up,
              worst_arc);
  // straight legs are exactly linear (degree 1 patch): only rounding of order eps * g
  STDG_CHECK(worst_down < 1e-9);
  STDG_CHECK(worst_up < 1e-9);
  STDG_CHECK(worst_arc < 1e-5 * g0);
  // bottom: horizontal tangent, lowest elevation -H-R
  STDG_CHECK_CLOSE(cl.g_dot_t(H + 0.5 * kPi * R, g), 0.0, 1e-5);
  STDG_CHECK_CLOSE(cl.elevation(H + 0.5 * kPi * R), -H - R, 1e-8);
  STDG_CHECK_CLOSE(cl.elevation(0.0), 0.0, 1e-12);
  STDG_CHECK_CLOSE(cl.elevation(cl.length()), 0.0, 1e-8);
}

STDG_TEST(noisy_points_least_squares_robustness) {
  const Reference h = helix(1.0, 0.3, 1.0);
  const auto clean = sample_points(h, positions(h.length, 400));
  std::printf("  noisy helix (400 points); error = rms/max distance of the fit to the true curve on a fine grid\n");
  std::printf("  %-8s %-12s %-8s %-10s %-10s | %-10s %-10s\n", "sigma", "mode", "patches",
              "rms err", "max err", "rms/sigma", "kappa err");
  for (real sigma : {1e-4, 1e-3, 1e-2}) {
    const auto noisy = add_noise(clean, sigma);
    real rms_ls = 0, rms_int = 0;
    for (int mode = 0; mode < 2; ++mode) {
      FitOptions o;
      o.tol = 6.0 * sigma;  // |noise| in 3D: 6 sigma is >5 std of the 3-component norm
      o.corner_angle = 0.0;
      o.pin_endpoints = false;
      if (mode == 1) {
        o.interpolate = true;
        o.interp_points = 4;
      }
      const Centerline cl = Centerline::fit(noisy, o);
      real s2 = 0, mx = 0, kerr = 0;
      const int ns = 2000;
      for (int k = 0; k <= ns; ++k) {
        // geometric error: the fit's own arc length differs from the true one (noisy
        // chords are longer), so compare distances to the true curve, not at equal s
        const real s = cl.length() * k / ns;
        const Sample q = cl.sample(s);
        const real d = distance_to(h, q.x);
        s2 += d * d;
        mx = std::max(mx, d);
        kerr = std::max(kerr, std::abs(q.kappa - h.kappa(0.0)));
      }
      const real rms = std::sqrt(s2 / (ns + 1));
      (mode == 0 ? rms_ls : rms_int) = rms;
      std::printf("  %-8.0e %-12s %-8zu %-10.2e %-10.2e | %-10.2f %-10.2e\n", sigma,
                  mode == 0 ? "least-sq" : "interpolate", cl.num_patches(), rms, mx, rms / sigma, kerr);
      if (mode == 0) {
        STDG_CHECK(cl.report().patches_over_tol == 0);
        // (the least-squares fit is biased by up to tol: degree/patches are the smallest
        // meeting tol = 6 sigma, so only the max error is bounded, by tol)
        STDG_CHECK(mx <= o.tol);
      }
    }
    // interpolation passes the noise through (distance to the true curve ~ sqrt(2) sigma,
    // the two components normal to the curve), the LSQ fit averages it
    STDG_CHECK(rms_ls < 0.5 * rms_int);  // measured ratio 0.2 .. 0.45
  }
}

STDG_TEST(corners_are_patch_breaks) {
  // L-shape with a sharp 90 degree corner, and a 3D corner of 60 degrees
  const std::vector<Vec3> pts = {{0, 0, 0},   {0.5, 0, 0}, {1.0, 0, 0}, {1.0, 0.3, 0},
                                 {1.0, 0.6, 0}, {1.0, 0.9, 0}, {1.0, 0.9 + 0.25, 0.25 * std::sqrt(3.0)},
                                 {1.0, 0.9 + 0.5, 0.5 * std::sqrt(3.0)}};
  const Centerline cl = Centerline::fit(pts);
  const FitReport& r = cl.report();
  STDG_CHECK(r.corner_indices.size() == 2);
  STDG_CHECK(r.corner_indices[0] == 2 && r.corner_indices[1] == 5);
  STDG_CHECK(cl.corner_arclengths().size() == 2);
  STDG_CHECK_CLOSE(cl.corner_arclengths()[0], 1.0, 1e-13);
  STDG_CHECK_CLOSE(cl.corner_arclengths()[1], 1.9, 1e-13);
  STDG_CHECK_CLOSE(cl.length(), 1.0 + 0.9 + 1.0, 1e-13);
  STDG_CHECK(cl.num_patches() == 3);
  // one-sided tangents at the corner, curvature zero away from it
  const Sample l = cl.sample(1.0, Side::left), rr = cl.sample(1.0, Side::right);
  STDG_CHECK_CLOSE(l.t[0], 1.0, 1e-14);
  STDG_CHECK_CLOSE(rr.t[1], 1.0, 1e-14);
  STDG_CHECK_CLOSE(rr.t[0], 0.0, 1e-14);
  const Sample l2 = cl.sample(1.9, Side::left), r2 = cl.sample(1.9, Side::right);
  STDG_CHECK_CLOSE(dot(l2.t, r2.t), 0.5, 1e-13);  // 60 degrees
  // the corner positions are interpolated exactly
  const Vec3 c = cl.position(1.0);
  STDG_CHECK_CLOSE(c[0], 1.0, 1e-14);
  STDG_CHECK_CLOSE(c[1], 0.0, 1e-14);
  STDG_CHECK_CLOSE(cl.sample(0.5).kappa, 0.0, 1e-12);
  // detection can be disabled and forced explicitly
  FitOptions o;
  o.corner_angle = 0.0;
  o.corners = {2};
  const Centerline c2 = Centerline::fit(pts, o);
  STDG_CHECK(c2.report().corner_indices.size() == 1);
  STDG_CHECK(c2.corner_arclengths().size() == 1);
}

STDG_TEST(mesh_mapping_aligned_with_corner) {
  const std::vector<Vec3> pts = {{0, 0, 0}, {0.5, 0, 0}, {1.0, 0, 0}, {1.0, 0.5, 0}, {1.0, 1.0, 0.5}};
  const Centerline cl = Centerline::fit(pts);
  const auto brk = aligned_breakpoints(cl, 0.3);
  // spans: [0,1] -> 4 elements, [1,1.5] -> 2, [1.5, 1.5+sqrt(.5)] -> 3
  STDG_CHECK(cl.corner_arclengths().size() == 2);
  STDG_CHECK_CLOSE(brk.front(), 0.0, 0.0);
  STDG_CHECK_CLOSE(brk.back(), cl.length(), 0.0);
  for (real c : cl.corner_arclengths())
    STDG_CHECK(std::any_of(brk.begin(), brk.end(), [&](real b) { return b == c; }));
  for (std::size_t i = 0; i + 1 < brk.size(); ++i) {
    STDG_CHECK(brk[i + 1] > brk[i]);
    STDG_CHECK(brk[i + 1] - brk[i] <= 0.3 + 1e-12);
  }
  const Vec3 g{0.0, 0.0, -9.81};
  const int deg = 5;
  const MeshGeometry m = map_to_mesh(cl, brk, deg, g);
  STDG_CHECK(m.num_elements == brk.size() - 1);
  STDG_CHECK(m.nodes == 6);
  const real pi = kPi;
  for (std::size_t e = 0; e < m.num_elements; ++e) {
    const real a = brk[e], b = brk[e + 1];
    STDG_CHECK(m.s[m.index(e, 0)] == a);
    STDG_CHECK(m.s[m.index(e, 5)] == b);
    for (std::size_t j = 0; j < m.nodes; ++j) {
      // CGL node ascending: s_j = (a+b)/2 - (b-a)/2 cos(pi j / N)
      const real sj = 0.5 * (a + b) - 0.5 * (b - a) * std::cos(pi * real(j) / deg);
      STDG_CHECK_CLOSE(m.s[m.index(e, j)], sj, 1e-14);
      // data equals the direct query (one-sided at the last node)
      const Sample q = cl.sample(m.s[m.index(e, j)], j == m.nodes - 1 ? Side::left : Side::right);
      for (std::size_t c = 0; c < 3; ++c) {
        STDG_CHECK_CLOSE(m.x[m.index(e, j)][c], q.x[c], 1e-14);
        STDG_CHECK_CLOSE(m.t[m.index(e, j)][c], q.t[c], 1e-14);
      }
      STDG_CHECK_CLOSE(m.g_dot_t[m.index(e, j)], dot(g, q.t), 1e-12);
      STDG_CHECK_CLOSE(m.elevation[m.index(e, j)], q.x[2], 1e-14);
      STDG_CHECK_CLOSE(m.kappa[m.index(e, j)], q.kappa, 1e-14);
    }
  }
  // elements next to the first corner (s = 1): last node of the left element sees the
  // incoming tangent (+x), first node of the right element the outgoing one (+y)
  std::size_t el = 0;
  while (brk[el + 1] < 1.0 - 1e-12) ++el;
  STDG_CHECK_CLOSE(m.t[m.index(el, 5)][0], 1.0, 1e-13);
  STDG_CHECK_CLOSE(m.t[m.index(el + 1, 0)][1], 1.0, 1e-13);
}

int main() { return stdg::test::run_all(); }

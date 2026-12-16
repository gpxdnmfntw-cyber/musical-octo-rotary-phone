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

// Regression bounds: the fits are deterministic (fixed seeds), so tangent and curvature
// errors are asserted against the values measured when the implementation was verified,
// times kSafety = 3 (headroom for different libm/FMA code generation across compilers).
// Theory (Markov: |p''| <= n^2(n^2-1)/3 (2/l)^2 |p|) only bounds these to ~30x the measured
// values, too loose to catch a 10x regression, hence the measured references.
constexpr real kSafety = 3.0;

}  // namespace

STDG_TEST(helix_error_vs_tolerance) {
  const Reference h = helix(1.0, 0.3, 2.0);  // analytic: L = 4 pi sqrt(1.09), kappa = 1/1.09
  STDG_CHECK_CLOSE(h.length, 4.0 * kPi * std::sqrt(1.09), 1e-14);
  std::printf("  helix, 200 points, 60%% spacing jitter, max_degree 12\n");
  std::printf("  %-8s %-8s %-4s %-10s %-10s %-10s %-10s %-10s\n", "tol", "patches", "deg",
              "residual", "|dL|", "pos", "tangent", "curvature");
  const real ref_tan[] = {4.55e-3, 1.46e-4, 1.07e-6, 3.74e-8};   // measured
  const real ref_kap[] = {1.70e-2, 2.04e-3, 1.09e-5, 9.62e-7};   // measured
  int ti = 0;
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
    STDG_CHECK(e.tan <= kSafety * ref_tan[ti]);
    STDG_CHECK(e.kappa <= kSafety * ref_kap[ti]);
    ++ti;
  }
}

STDG_TEST(helix_error_vs_degree) {
  const Reference h = helix(1.0, 0.3, 2.0);
  const real tol = 1e-6;
  std::printf("  helix, tol 1e-6, 400 uniform points, c1 off/on\n");
  std::printf("  %-4s %-3s %-8s %-10s %-10s %-10s %-10s\n", "deg", "c1", "patches", "|dL|", "pos",
              "tangent", "curvature");
  // measured {pos, kappa} for deg 3,4,6,8,12 x c1 off/on
  const real ref_pos[5][2] = {{9.41e-6, 5.98e-6}, {3.66e-7, 3.87e-7}, {5.26e-7, 7.24e-7},
                              {8.09e-7, 9.68e-7}, {3.13e-7, 3.83e-7}};
  const real ref_kap[5][2] = {{8.58e-3, 8.58e-3}, {4.43e-4, 4.43e-4}, {4.17e-4, 4.17e-4},
                              {3.87e-4, 4.70e-4}, {7.59e-5, 9.91e-5}};
  int di = 0;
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
      STDG_CHECK(e.pos <= kSafety * ref_pos[di][c1 ? 1 : 0]);
      STDG_CHECK(e.kappa <= kSafety * ref_kap[di][c1 ? 1 : 0]);
      if (deg >= 4) STDG_CHECK(cl.report().patches_over_tol == 0);
    }
    ++di;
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
  // measured with breaks: bend/legs curvature error and position error per tol
  const real ref_kb[] = {9.84e-4, 7.16e-5, 2.95e-7}, ref_kl[] = {1.90e-4, 7.74e-5, 5.11e-8};
  const real ref_pos[] = {5.64e-6, 7.02e-8, 4.77e-10};
  int bi = 0;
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
        STDG_CHECK(e.pos <= kSafety * ref_pos[bi]);
        STDG_CHECK(kb <= kSafety * ref_kb[bi]);
        STDG_CHECK(kl <= kSafety * ref_kl[bi]);
        STDG_CHECK(std::abs(cl.length() - b.length) <= 4.0 * tol);
      }
    }
    ++bi;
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
      o.pin_endpoints = false;  // default corner detection: must not fire on noise
      if (mode == 1) {
        o.c1 = false;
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
        STDG_CHECK(cl.report().corner_indices.empty());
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
  STDG_CHECK_CLOSE(cl.corner_arclengths()[1], 1.9, 1e-12);
  STDG_CHECK_CLOSE(cl.length(), 1.0 + 0.9 + 1.0, 1e-12);
  STDG_CHECK(cl.num_patches() == 3);
  // one-sided tangents at the corner, curvature zero away from it
  const Sample l = cl.sample(1.0, Side::left), rr = cl.sample(1.0, Side::right);
  STDG_CHECK_CLOSE(l.t[0], 1.0, 1e-14);
  STDG_CHECK_CLOSE(rr.t[1], 1.0, 1e-14);
  STDG_CHECK_CLOSE(rr.t[0], 0.0, 1e-14);
  const real s2 = cl.corner_arclengths()[1];  // exact break value (not the literal 1.9)
  const Sample l2 = cl.sample(s2, Side::left), r2 = cl.sample(s2, Side::right);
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

STDG_TEST(mesh_mapping_independent_reference) {
  // Three legs with two 90 degree corners: (0,0,0)->(1,0,0)->(1,1,0)->(1,1,0.6).
  // The reference is analytic and independent of the Centerline queries.
  const std::vector<real> legs{1.0, 1.0, 0.6};
  const std::vector<Vec3> dirs{{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
  const std::vector<Vec3> start{{0, 0, 0}, {1, 0, 0}, {1, 1, 0}};
  auto ref_x = [&](real s, std::size_t leg) {
    Vec3 p = start[leg];
    const real o = s - (leg == 0 ? 0.0 : leg == 1 ? 1.0 : 2.0);
    for (std::size_t c = 0; c < 3; ++c) p[c] += o * dirs[leg][c];
    return p;
  };
  std::vector<Vec3> pts;
  for (std::size_t leg = 0; leg < 3; ++leg)
    for (int k = 0; k < 10 + (leg == 2 ? -4 : 0); ++k)
      pts.push_back(ref_x(real(leg == 0 ? 0 : leg == 1 ? 1 : 2) + legs[leg] * k / (leg == 2 ? 6.0 : 10.0), leg));
  pts.push_back({1, 1, 0.6});
  const Centerline cl = Centerline::fit(pts);
  STDG_CHECK(cl.corner_arclengths().size() == 2);
  STDG_CHECK_CLOSE(cl.length(), 2.6, 1e-9);
  const auto brk = aligned_breakpoints(cl, 0.3);
  for (real c : {1.0, 2.0})
    STDG_CHECK(std::any_of(brk.begin(), brk.end(), [&](real b) { return std::abs(b - c) < 1e-9; }));
  for (std::size_t i = 0; i + 1 < brk.size(); ++i) {
    STDG_CHECK(brk[i + 1] > brk[i]);
    STDG_CHECK(brk[i + 1] - brk[i] <= 0.3 + 1e-12);
  }
  const Vec3 g{0.0, 0.0, -9.81};
  const int deg = 5;
  const MeshGeometry m = map_to_mesh(cl, brk, deg, g);
  STDG_CHECK(m.num_elements == brk.size() - 1 && m.nodes == 6);
  for (std::size_t e = 0; e < m.num_elements; ++e) {
    const real a = brk[e], b = brk[e + 1];
    const std::size_t leg = (a + b) / 2 < 1.0 ? 0 : (a + b) / 2 < 2.0 ? 1 : 2;
    for (std::size_t j = 0; j < m.nodes; ++j) {
      // ascending CGL nodes (analytic), position/tangent/g.t from the analytic leg
      const real sj = j == 0 ? a : j == 5 ? b : 0.5 * (a + b) - 0.5 * (b - a) * std::cos(kPi * real(j) / deg);
      const std::size_t k = m.index(e, j);
      STDG_CHECK_CLOSE(m.s[k], sj, 1e-13);
      const Vec3 xr = ref_x(sj, leg);
      for (std::size_t c = 0; c < 3; ++c) {
        STDG_CHECK_CLOSE(m.x[k][c], xr[c], 1e-9);
        STDG_CHECK_CLOSE(m.t[k][c], dirs[leg][c], 1e-9);  // one-sided at corner nodes
      }
      STDG_CHECK_CLOSE(m.g_dot_t[k], dot(g, dirs[leg]), 1e-8);
      STDG_CHECK_CLOSE(m.elevation[k], xr[2], 1e-9);
      STDG_CHECK_CLOSE(m.kappa[k], 0.0, 1e-8);
    }
  }
  // breaks that miss a corner are rejected instead of silently mixing both sides
  const std::vector<real> bad{0.0, 1.3, 2.6};
  bool threw = false;
  try { (void)map_to_mesh(cl, bad, 3, g); } catch (const stdg::contract_violation&) { threw = true; }
  STDG_CHECK(threw);
  // elevation derived from an arbitrary gravity vector: g = -9.81 y_hat -> elevation = y
  const MeshGeometry my = map_to_mesh(cl, brk, 3, Vec3{0.0, -9.81, 0.0});
  for (std::size_t k = 0; k < my.s.size(); ++k) STDG_CHECK_CLOSE(my.elevation[k], my.x[k][1], 1e-14);
}

int main() { return stdg::test::run_all(); }

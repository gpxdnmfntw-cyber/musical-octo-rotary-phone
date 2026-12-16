// Runtime EOS of candidate (A), s(rho, e): jets, exact derivatives (complex step and dual
// numbers), thermodynamic identities, consistency with IF97 within the table's recorded
// errors, extension and blend continuity, evaluation status, inverse e(rho, p), and the
// absence of allocation. Tables are built from the IF97 reference by the test-only fitter
// (surrogate_a_fit.hpp).

#include <algorithm>
#include <atomic>
#include <cmath>
#include <complex>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <new>
#include <random>
#include <vector>

#include "eos/surrogate_a_fit.hpp"
#include "test_util.hpp"

// ---- allocation counter (replaces the global allocation functions of this test binary) ----
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wmismatched-new-delete"
static std::atomic<long> g_allocs{0};
void* operator new(std::size_t n) {
  g_allocs.fetch_add(1, std::memory_order_relaxed);
  if (void* p = std::malloc(n ? n : 1)) return p;
  throw std::bad_alloc();
}
void operator delete(void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
#pragma GCC diagnostic pop

using namespace stdg;
using namespace stdg::eos::surrogate_a;
using namespace stdg::eos::surrogate_a::testing;
namespace i97 = stdg::eos::if97;

namespace {

using cplx = std::complex<double>;
constexpr double eps = std::numeric_limits<double>::epsilon();

// Forward dual number with one derivative direction (test-local scalar type).
struct dual1 {
  double v = 0, d = 0;
  dual1() = default;
  dual1(double a) : v(a) {}  // NOLINT
  dual1(double a, double b) : v(a), d(b) {}
};
dual1 operator+(dual1 a, dual1 b) { return {a.v + b.v, a.d + b.d}; }
dual1 operator-(dual1 a, dual1 b) { return {a.v - b.v, a.d - b.d}; }
dual1 operator*(dual1 a, dual1 b) { return {a.v * b.v, a.d * b.v + a.v * b.d}; }
dual1 operator/(dual1 a, dual1 b) {
  const double q = a.v / b.v;
  return {q, (a.d - q * b.d) / b.v};
}
double value(const dual1& a) { return a.v; }
dual1 log(const dual1& a) { return {std::log(a.v), a.d / a.v}; }

struct tables {
  std::unique_ptr<owned_table> liquid1, liquid3, vapour;
  tables() {
    liquid1 = make_liquid(1);
    liquid3 = make_liquid(3);
    vapour = make_vapour();
    record_errors(*liquid1, i97::Equation::region1);
    record_errors(*liquid3, i97::Equation::region1);
    record_errors(*vapour, i97::Equation::region2);
  }
};
tables& T() {
  static tables t;
  return t;
}

/// Quasi-random reference point of a patch strictly inside, mapped to (rho, e).
std::array<real, 2> sample(const patch_view& pt, std::mt19937& g, real inner = 0.98) {
  std::uniform_real_distribution<real> u(-inner, inner);
  return patch_point(pt, u(g), u(g));
}

real rel(real a, real b, real floor = 0) { return std::abs(a - b) / (std::max({std::abs(a), std::abs(b), floor})); }

}  // namespace

STDG_TEST(jet_arithmetic_and_series_derivatives) {
  // f(x,y) = 1/(1 + x + 2y^2) * (1 + x y) at (0.3, 0.2): Taylor coefficients vs closed forms
  const double x0 = 0.3, y0 = 0.2;
  const jet<double> X = jet<double>::variable(x0, 0), Y = jet<double>::variable(y0, 1);
  const jet<double> one(1.0);
  const jet<double> f = (one + X * Y) / (one + X + shifted(scaled(Y * Y, 2.0), 0.0));
  // derivative checks by complex step on the same formula
  const double h = 1e-30;
  auto F = [](cplx x, cplx y) { return (1.0 + x * y) / (1.0 + x + 2.0 * y * y); };
  STDG_CHECK_CLOSE(f.c[0], F(x0, y0).real(), 1e-14);
  STDG_CHECK_CLOSE(f.deriv(1, 0), F(cplx(x0, h), y0).imag() / h, 1e-12);
  STDG_CHECK_CLOSE(f.deriv(0, 1), F(x0, cplx(y0, h)).imag() / h, 1e-12);
  // second derivative f_xy: complex step of the analytic f_x
  auto Fx = [](cplx x, cplx y) {
    const cplx den = 1.0 + x + 2.0 * y * y;
    return y / den - (1.0 + x * y) / (den * den);
  };
  STDG_CHECK_CLOSE(f.deriv(1, 1), Fx(x0, cplx(y0, h)).imag() / h, 1e-12);
  // Chebyshev derivatives vs the coefficient-space derivative of stdg::cheb
  std::array<double, 7> c{0.3, -1.2, 0.5, 0.9, -0.4, 0.2, 0.05};
  const auto d1 = cheb::derivative(c), d2 = cheb::derivative(d1), d3 = cheb::derivative(d2);
  for (double x : {-0.9, -0.2, 0.0, 0.55, 0.97}) {
    const auto tau = series_taylor<double>(std::span<const double>(c), x);
    STDG_CHECK_CLOSE(tau[0], cheb::eval(c, x), 1e-13);
    STDG_CHECK_CLOSE(tau[1], cheb::eval(d1, x), 1e-12);
    STDG_CHECK_CLOSE(tau[2] * 2, cheb::eval(d2, x), 1e-11);
    STDG_CHECK_CLOSE(tau[3] * 6, cheb::eval(d3, x), 1e-10);
  }
}

STDG_TEST(complex_step_exactness_of_all_derivatives) {
  std::mt19937 g(7);
  double worst = 0;
  long n = 0;
  for (const owned_table* tb : {T().liquid1.get(), T().liquid3.get(), T().vapour.get()}) {
    const entropy_eos eos(tb->view());
    for (int k = 0; k < 400; ++k) {
      const auto& pt = tb->patches[static_cast<std::size_t>(k) % tb->patches.size()];
      const auto [rho, e] = sample(pt, g);
      const auto s0 = eos.state<real>(rho, e);
      if (s0.status != eval_status::in_table) continue;
      const double hr = 1e-30 * rho, he = 1e-30 * std::max(std::abs(e), 1.0);
      const auto sr = eos.state<cplx>(cplx(rho, hr), cplx(e, 0));
      const auto se = eos.state<cplx>(cplx(rho, 0), cplx(e, he));
      auto chk = [&](const char* what, double analytic, double cs) {
        const double scale = std::max(std::abs(analytic), std::abs(cs));
        const double err = scale > 0 ? std::abs(analytic - cs) / scale : 0.0;
        worst = std::max(worst, err);
        ++n;
        if (!(err <= 1e-9)) {
          char b[200];
          std::snprintf(b, sizeof b, "%s: jet %.15g complex step %.15g", what, analytic, cs);
          STDG_CHECK_CLOSE(analytic, cs, 1e-9 * scale);
          (void)b;
        }
      };
      // d/drho of each quantity is the next entry of the jet
      chk("s_rho", s0.s_rho, sr.s.imag() / hr);
      chk("s_rhorho", s0.s_rhorho, sr.s_rho.imag() / hr);
      chk("s_rhoe", s0.s_rhoe, sr.s_e.imag() / hr);
      chk("s_rhorhorho", s0.s_rhorhorho, sr.s_rhorho.imag() / hr);
      chk("s_rhorhoe", s0.s_rhorhoe, sr.s_rhoe.imag() / hr);
      chk("s_rhoee", s0.s_rhoee, sr.s_ee.imag() / hr);
      chk("s_e", s0.s_e, se.s.imag() / he);
      chk("s_ee", s0.s_ee, se.s_e.imag() / he);
      chk("s_eee", s0.s_eee, se.s_ee.imag() / he);
      chk("T_rho", s0.T_rho, sr.temperature.imag() / hr);
      chk("T_e", s0.T_e, se.temperature.imag() / he);
      chk("T_rhorho", s0.T_rhorho, sr.T_rho.imag() / hr);
      chk("T_rhoe", s0.T_rhoe, sr.T_e.imag() / hr);
      chk("T_ee", s0.T_ee, se.T_e.imag() / he);
      chk("p_rho", s0.p_rho, sr.p.imag() / hr);
      chk("p_e", s0.p_e, se.p.imag() / he);
      chk("p_rhorho", s0.p_rhorho, sr.p_rho.imag() / hr);
      chk("p_rhoe", s0.p_rhoe, sr.p_e.imag() / hr);
      chk("p_rhoe(e)", s0.p_rhoe, se.p_rho.imag() / he);
      chk("p_ee", s0.p_ee, se.p_e.imag() / he);
      chk("c2_rho", s0.c2_rho, sr.c2.imag() / hr);
      chk("c2_e", s0.c2_e, se.c2.imag() / he);
      chk("g_rho", s0.g_rho, sr.g.imag() / hr);
      chk("g_e", s0.g_e, se.g.imag() / he);
    }
  }
  std::printf("  complex-step: %ld comparisons, worst relative disagreement %.3g\n", n, worst);
  STDG_CHECK(n > 5000);
}

STDG_TEST(dual_numbers_propagate_through_the_whole_chain) {
  std::mt19937 g(11);
  const entropy_eos eos(T().liquid3->view());
  for (int k = 0; k < 100; ++k) {
    const auto [rho, e] = sample(T().liquid3->patches[static_cast<std::size_t>(k) % 3], g);
    const auto s0 = eos.state<real>(rho, e);
    const auto dr = eos.state<dual1>(dual1(rho, 1), dual1(e, 0));
    const auto de = eos.state<dual1>(dual1(rho, 0), dual1(e, 1));
    STDG_CHECK_CLOSE(dr.p.v, s0.p, 1e-9 * std::abs(s0.p));
    STDG_CHECK_CLOSE(dr.p.d, s0.p_rho, 1e-9 * std::abs(s0.p_rho));
    STDG_CHECK_CLOSE(de.p.d, s0.p_e, 1e-9 * std::abs(s0.p_e));
    STDG_CHECK_CLOSE(dr.p_rho.d, s0.p_rhorho, 1e-8 * std::abs(s0.p_rhorho) + 1e-12);
    STDG_CHECK_CLOSE(de.c2.d, s0.c2_e, 1e-9 * std::abs(s0.c2_e));
    STDG_CHECK_CLOSE(dr.c2.d, s0.c2_rho, 1e-9 * std::abs(s0.c2_rho));
  }
}

STDG_TEST(thermodynamic_identities) {
  std::mt19937 g(3);
  double worst_c2 = 0, worst_maxwell = 0, worst_isentrope = 0;
  for (const owned_table* tb : {T().liquid3.get(), T().vapour.get()}) {
    const entropy_eos eos(tb->view());
    for (int k = 0; k < 200; ++k) {
      const auto& pt = tb->patches[static_cast<std::size_t>(k) % tb->patches.size()];
      const auto [rho, e] = sample(pt, g, 0.9);
      const auto s = eos.state<real>(rho, e);
      STDG_CHECK(s.status == eval_status::in_table);
      // T = 1/s_e, p = -rho^2 s_rho / s_e
      STDG_CHECK_CLOSE(s.temperature * s.s_e, 1.0, 4 * eps);
      STDG_CHECK_CLOSE(s.p, -rho * rho * s.s_rho / s.s_e, 8 * eps * std::abs(s.p));
      // T3 P3.2: c^2 = 2p/rho - rho^2/s_e^3 (s_e^2 s_rr - 2 s_e s_r s_re + s_r^2 s_ee)
      const double c2b = 2 * s.p / rho - rho * rho / (s.s_e * s.s_e * s.s_e) *
          (s.s_e * s.s_e * s.s_rhorho - 2 * s.s_e * s.s_rho * s.s_rhoe + s.s_rho * s.s_rho * s.s_ee);
      worst_c2 = std::max(worst_c2, rel(s.c2, c2b));
      // Maxwell: s_rho_e = -T_rho/T^2 = -(p_e T - p T_e)/(rho^2 T^2)
      const double m1 = -s.T_rho / (s.temperature * s.temperature);
      const double m2 = -(s.p_e * s.temperature - s.p * s.T_e) / (rho * rho * s.temperature * s.temperature);
      worst_maxwell = std::max({worst_maxwell, rel(m1, s.s_rhoe), rel(m2, s.s_rhoe)});
      STDG_CHECK(s.cv > 0 && s.c2 > 0 && s.temperature > 0);
      STDG_CHECK_CLOSE(s.gruneisen, s.p_e / rho, 4 * eps * std::abs(s.gruneisen));
      // c^2 = (dp/drho)_s by integrating the isentrope: s fixed, e'(rho) = p/rho^2 (the exact
      // ODE); compare Delta p / Delta rho of a 4th-order central stencil of a RK4 isentrope.
      const double h = 1e-4 * rho;
      auto isentrope_p = [&](double dr) {
        // integrate de/drho = p/rho^2 from rho to rho+dr in 8 RK4 steps
        double r = rho, ee = e;
        const int ns = 8;
        const double hs = dr / ns;
        auto f = [&](double rr, double e2) { return eos.pressure(rr, e2).p / (rr * rr); };
        for (int i = 0; i < ns; ++i) {
          const double k1 = f(r, ee), k2 = f(r + hs / 2, ee + hs / 2 * k1), k3 = f(r + hs / 2, ee + hs / 2 * k2),
                       k4 = f(r + hs, ee + hs * k3);
          ee += hs / 6 * (k1 + 2 * k2 + 2 * k3 + k4);
          r += hs;
        }
        return eos.pressure(r, ee).p;
      };
      const double dpdr = (-isentrope_p(2 * h) + 8 * isentrope_p(h) - 8 * isentrope_p(-h) + isentrope_p(-2 * h)) / (12 * h);
      worst_isentrope = std::max(worst_isentrope, rel(dpdr, s.c2));
    }
  }
  std::printf("  identities: c2 form %.3g, Maxwell %.3g, isentropic dp/drho vs c2 %.3g\n", worst_c2,
              worst_maxwell, worst_isentrope);
  // The c^2 forms are two evaluations of the same jet: agreement at rounding level of the
  // third-order recurrences; the Maxwell relation likewise.
  STDG_CHECK(worst_c2 < 1e-8);
  STDG_CHECK(worst_maxwell < 1e-8);
  // The isentrope check is limited by the stencil truncation (h = 1e-4 rho, 4th order) and
  // by the evaluation noise of p divided by h.
  STDG_CHECK(worst_isentrope < 1e-5);
}

STDG_TEST(consistency_with_if97_within_recorded_errors) {
  struct Case {
    const owned_table* tb;
    i97::Equation eq;
    const char* name;
  };
  for (const Case& cs : {Case{T().liquid1.get(), i97::Equation::region1, "liquid 1 patch"},
                         Case{T().liquid3.get(), i97::Equation::region1, "liquid 3 patches"},
                         Case{T().vapour.get(), i97::Equation::region2, "vapour"}}) {
    const entropy_eos eos(cs.tb->view());
    const error_header& h = eos.errors();
    std::mt19937 g(5);
    deviation worst;
    for (int k = 0; k < 300; ++k) {
      const auto& pt = cs.tb->patches[static_cast<std::size_t>(k) % cs.tb->patches.size()];
      const auto [rho, e] = sample(pt, g, 0.999);
      const deviation d = compare(eos, cs.eq, rho, e);
      STDG_CHECK(d.ok);
      worst.dT = std::max(worst.dT, d.dT);
      worst.dp = std::max(worst.dp, d.dp);
      worst.dc2 = std::max(worst.dc2, d.dc2);
      worst.dcv = std::max(worst.dcv, d.dcv);
      worst.dg = std::max(worst.dg, d.dg);
    }
    std::printf("  %s: recorded dT %.2g dp/(rho c2) %.2g dc2 %.2g dcv %.2g dg %.2g | sampled %.2g %.2g %.2g %.2g %.2g\n",
                cs.name, h.dT_abs, h.dp_rel_rhoc2, h.dc2_rel, h.dcv_rel, h.dg_abs, worst.dT, worst.dp,
                worst.dc2, worst.dcv, worst.dg);
    STDG_CHECK(worst.dT <= h.dT_abs);
    STDG_CHECK(worst.dp <= h.dp_rel_rhoc2);
    STDG_CHECK(worst.dc2 <= h.dc2_rel);
    STDG_CHECK(worst.dcv <= h.dcv_rel);
    STDG_CHECK(worst.dg <= h.dg_abs);
    // the recorded errors are themselves finite and nonzero (a measurement happened)
    STDG_CHECK(h.dc2_rel > 0 && std::isfinite(h.dc2_rel));
  }
}

STDG_TEST(status_in_table_extended_invalid) {
  const entropy_eos liq(T().liquid3->view());
  const auto& pts = T().liquid3->patches;
  std::mt19937 g(2);
  for (int k = 0; k < 60; ++k) {
    const auto [rho, e] = sample(pts[static_cast<std::size_t>(k) % 3], g);
    const auto s = liq.state<real>(rho, e);
    STDG_CHECK(s.status == eval_status::in_table);
    STDG_CHECK(s.n_patches >= 1);
  }
  // band-normal exits of every patch (x = +-1.5) and primary exits of the table ends
  for (std::size_t k = 0; k < pts.size(); ++k)
    for (double x : {-1.5, 1.5, -4.0, 4.0}) {
      const auto [rho, e] = patch_point(pts[k], x, 0.0);
      const auto s = liq.state<real>(rho, e);
      // a cubic continuation can lose c^2 > 0 a few band widths out; that is reported as invalid
      STDG_CHECK(s.status == eval_status::extended || (std::abs(x) > 2 && s.status == eval_status::invalid));
      if (std::abs(x) < 2) STDG_CHECK(s.status == eval_status::extended);
      STDG_CHECK(s.n_patches == 0);
      STDG_CHECK(std::isfinite(s.s));
    }
  {
    const auto [r_lo, e_lo] = patch_point(pts.front(), 0.0, -1.2);
    const auto [r_hi, e_hi] = patch_point(pts.back(), 0.0, 1.2);
    STDG_CHECK(liq.state<real>(r_lo, e_lo).status == eval_status::extended);
    STDG_CHECK(liq.state<real>(r_hi, e_hi).status == eval_status::extended);
  }
  // blend zone: inside two patches
  {
    // overlap of patches 0 and 1 in e: [u0_1 - hu_1, u0_0 + hu_0]
    const double e_mid = 0.5 * ((pts[1].u0 - pts[1].hu) + (pts[0].u0 + pts[0].hu));
    const double q = clenshaw(pts[0].a, (e_mid - pts[0].u0) / pts[0].hu);
    const auto s = liq.state<real>(std::exp(q), e_mid);
    STDG_CHECK(s.status == eval_status::in_table);
    STDG_CHECK(s.n_patches == 2);
  }
  // invalid: non-positive or non-finite density, NaN energy
  for (double rho : {0.0, -3.0, std::numeric_limits<double>::quiet_NaN()}) {
    STDG_CHECK(liq.state<real>(rho, 4e5).status == eval_status::invalid);
  }
  STDG_CHECK(liq.state<real>(900.0, std::numeric_limits<double>::quiet_NaN()).status == eval_status::invalid);
  // invalid: a table whose entropy decreases with energy (T < 0) and one that is flat (T infinite)
  for (double slope : {-1.0, 0.0}) {
    std::vector<real> a{0.0}, w{1.0}, c((fit_n + 1) * (fit_n + 1), 0.0);
    c[0 * (fit_n + 1) + 1] = slope;  // sigma = slope * y, y = secondary (energy) coordinate
    patch_view pv;
    pv.shear = shear_kind::in_energy;
    pv.u0 = 0;
    pv.hu = 1;
    pv.a = a;
    pv.w = w;
    pv.nx = pv.ny = fit_n;
    pv.c = c;
    std::vector<patch_view> pvs{pv};
    const entropy_eos bad(table_view{pvs, T().liquid1->ramp, {}});
    STDG_CHECK(bad.state<real>(1.0, 0.1).status == eval_status::invalid);
  }
}

namespace {

// directional Taylor coefficients g_k(tau) of s along (drho, de) from the jet
std::array<double, 4> along(const entropy_eos& eos, double rho, double e, double dr, double de) {
  const auto er = entropy_jet<real>(eos.table(), rho, e);
  std::array<double, 4> gk{};
  for (int i = 0; i <= 3; ++i)
    for (int j = 0; i + j <= 3; ++j) gk[static_cast<std::size_t>(i + j)] += er.s.coef(i, j) * std::pow(dr, i) * std::pow(de, j);
  return gk;
}

}  // namespace

STDG_TEST(extension_is_C3_across_every_free_edge_in_every_direction) {
  // For each patch edge not shared with a neighbour, take points on the edge, directions
  // normal to the edge and oblique to it (in reference coordinates), and compare the
  // directional jets g_k (k = 0..3, Taylor coefficients of s along the line) just inside (-d)
  // and just outside (+d). If s is C^3 across the edge the jump |g_k(+d) - g_k(-d)| is O(d)
  // (it is the integral of g_k', bounded), so it shrinks by 10 when d does; a C^2-only join
  // leaves an O(1) jump in g_3 and the raw polynomial past the edge an enormous one.
  long ncheck = 0;
  double worst_ratio = 0;
  for (const owned_table* tb : {T().liquid3.get(), T().vapour.get()}) {
    const entropy_eos eos(tb->view());
    for (std::size_t k = 0; k < tb->patches.size(); ++k) {
      const patch_view& pt = tb->patches[k];
      for (int edge = 0; edge < 4; ++edge) {
        if (pt.ramp[static_cast<std::size_t>(edge)] > 0) continue;  // shared edge: other patch takes over
        const bool xedge = edge < 2;
        const double sgn = (edge % 2 == 0) ? -1.0 : 1.0;
        for (double along_pos : {-0.6, 0.1, 0.7}) {
          for (double obliq : {0.0, 0.7, -0.7}) {
            const double xe = xedge ? sgn : along_pos, ye = xedge ? along_pos : sgn;
            const double dx = xedge ? sgn : obliq, dy = xedge ? obliq : sgn;
            auto P = [&](double tau) { return patch_point(pt, xe + tau * dx, ye + tau * dy); };
            const double d0 = 1e-3;
            const auto p0 = P(0.0), pm = P(-d0);
            // physical direction of the line: inner chord extended straight through the edge
            const double vr = (p0[0] - pm[0]) / d0, ve = (p0[1] - pm[1]) / d0;
            auto jump = [&](double dd, std::size_t m, bool& outside) {
              const auto gm = along(eos, p0[0] - dd * vr, p0[1] - dd * ve, vr, ve);
              const auto gp = along(eos, p0[0] + dd * vr, p0[1] + dd * ve, vr, ve);
              // only edges not covered by a second patch just inside are C^3 by construction; where
              // two patches overlap at a lateral edge the join is bounded by their fit difference
              outside = eos.state<real>(p0[0] + dd * vr, p0[1] + dd * ve).status != eval_status::in_table &&
                        eos.state<real>(p0[0] - dd * vr, p0[1] - dd * ve).n_patches == 1;
              return std::array<double, 2>{std::abs(gp[m] - gm[m]), std::abs(gm[m]) + std::abs(gp[m])};
            };
            for (std::size_t m = 0; m < 4; ++m) {
              bool o1 = false, o2 = false;
              const auto j1 = jump(1e-4, m, o1), j2 = jump(1e-5, m, o2);
              if (!o1 || !o2) continue;  // chord re-entered the table (curved band)
              // noise floor of the third-order recurrences: 1e3 eps relative
              const double floor = 1e3 * eps * j1[1];
              const bool ok = j2[0] <= 0.2 * j1[0] + floor;
              if (j1[0] > floor) worst_ratio = std::max(worst_ratio, j2[0] / j1[0]);
              if (!ok) {
                char b[200];
                std::snprintf(b, sizeof b, "patch %zu edge %d pos %.1f obl %.1f order %zu: jump %.3g (d=1e-4) -> %.3g (d=1e-5)",
                              k, edge, along_pos, obliq, m, j1[0], j2[0]);
                stdg::test::report(__FILE__, __LINE__, b);
              }
              ++ncheck;
            }
          }
        }
      }
    }
  }
  std::printf("  extension continuity: %ld comparisons, worst jump ratio d/10 vs d: %.3g (0.1 = linear)\n", ncheck, worst_ratio);
  STDG_CHECK(ncheck > 200);
}

STDG_TEST(extension_stays_bounded_where_the_raw_polynomial_explodes) {
  const entropy_eos eos(T().liquid1->view());
  const patch_view& pt = T().liquid1->patches[0];
  const auto edge = patch_point(pt, 1.0, 0.0);
  const double s_edge = eos.state<real>(edge[0], edge[1]).s;
  double prev = 0;
  for (double x : {1.5, 2.5, 4.0, 8.0}) {
    const auto [rho, e] = patch_point(pt, x, 0.0);
    const auto s = eos.state<real>(rho, e);
    STDG_CHECK(s.status == eval_status::extended || s.status == eval_status::invalid);
    STDG_CHECK(std::isfinite(s.s));
    // cubic growth in the distance: |s - s_edge| <= K (x-1)^3 with K from the edge derivatives
    const double dev = std::abs(s.s - s_edge);
    STDG_CHECK(dev >= prev * 0.999 || dev < 1e3 * eps * std::abs(s_edge));
    prev = dev;
  }
  // growth between x = 4 and x = 8 is at most the cubic ratio ((7/3)^3 ~ 12.7) times a margin
  // for the lower-order terms; a degree-16 Chebyshev polynomial would grow like T_16(x) ~ 1e12.
  const auto s4 = eos.state<real>(patch_point(pt, 4.0, 0.0)[0], patch_point(pt, 4.0, 0.0)[1]);
  const auto s8 = eos.state<real>(patch_point(pt, 8.0, 0.0)[0], patch_point(pt, 8.0, 0.0)[1]);
  STDG_CHECK(std::abs(s8.s - s_edge) <= 16 * std::abs(s4.s - s_edge) + 1e-9);
}

STDG_TEST(blend_across_patch_boundaries) {
  const owned_table& tb = *T().liquid3;
  const entropy_eos eos(tb.view());
  const auto& pts = tb.patches;
  // sweep e through the whole table along the band centre: status always in_table, the
  // number of containing patches goes 1 -> 2 -> 1 -> 2 -> 1, values follow IF97 within the
  // recorded errors, and the first four derivatives of s(e) along the sweep are continuous.
  const double e0 = pts.front().u0 - pts.front().hu, e1 = pts.back().u0 + pts.back().hu;
  std::vector<std::size_t> counts;
  double prev_s = 0;
  const int n = 4000;
  double max_ds_rel = 0;
  for (int i = 1; i < n; ++i) {
    const double e = e0 + (e1 - e0) * i / n;
    // centre of the band at this energy from the patch that contains e best (first patch whose t is inside)
    std::size_t kk = 0;
    for (std::size_t k = 0; k < pts.size(); ++k)
      if (std::abs((e - pts[k].u0) / pts[k].hu) <= 1) { kk = k; break; }
    const double q = clenshaw(pts[kk].a, (e - pts[kk].u0) / pts[kk].hu);
    const auto s = eos.state<real>(std::exp(q), e);
    STDG_CHECK(s.status == eval_status::in_table);
    if (counts.empty() || counts.back() != s.n_patches) counts.push_back(s.n_patches);
    if (i > 1) max_ds_rel = std::max(max_ds_rel, std::abs(s.s - prev_s) / (std::abs(s.s_e) * (e1 - e0) / n));
    prev_s = s.s;
  }
  STDG_CHECK(counts == (std::vector<std::size_t>{1, 2, 1, 2, 1}));
  // |Delta s| per step must equal s_e * Delta e up to the variation of s_e over the step
  STDG_CHECK(max_ds_rel < 1.01);
  // The blend equals the unblended neighbour where the other weight vanishes: just inside the
  // edge of patch 0 that it shares with patch 1, the blended state equals patch 1 alone.
  const auto only1 = tb.subset({1});
  const entropy_eos eos1(table_view{only1, tb.ramp, {}});
  const double e_edge = pts[0].u0 + pts[0].hu;
  for (double frac : {1e-1, 1e-2, 1e-3}) {
    const double e = e_edge - frac * pts[0].ramp[3] * pts[0].hu;  // inside patch 0 by frac of the ramp
    const double q = clenshaw(pts[1].a, (e - pts[1].u0) / pts[1].hu);
    const auto a = eos.state<real>(std::exp(q), e), b = eos1.state<real>(std::exp(q), e);
    STDG_CHECK(a.n_patches == 2);
    // the weight of patch 0 is O(frac^4) there (septic smoothstep), so all orders agree to that
    const double w0 = std::pow(frac, 4) * 35;  // S(u) <= 35 u^4 for u = frac
    for (double d : {std::abs(a.s - b.s) / std::abs(b.s), std::abs(a.temperature - b.temperature) / b.temperature,
                     std::abs(a.p - b.p) / (e * 0 + std::abs(b.p) + 1e6), std::abs(a.c2 - b.c2) / b.c2})
      STDG_CHECK(d <= 10 * w0 * (T().liquid3->errors.dc2_rel + 1e-9) + 64 * eps);
  }
}

STDG_TEST(inverse_energy_newton_with_bracket) {
  std::mt19937 g(13);
  for (const owned_table* tb : {T().liquid3.get(), T().vapour.get()}) {
    const entropy_eos eos(tb->view());
    int total_it = 0, n = 0;
    for (int k = 0; k < 150; ++k) {
      const auto& pt = tb->patches[static_cast<std::size_t>(k) % tb->patches.size()];
      const auto [rho, e] = sample(pt, g, 0.9);
      const auto st = eos.state<real>(rho, e);
      const inverse_result r = eos.solve_energy(rho, st.p);
      STDG_CHECK(r.converged);
      STDG_CHECK(r.status == eval_status::in_table);
      // e recovered to the conditioning of the inverse: the residual in p is at the noise
      // floor of the series evaluation, 8 eps (|p| + rho^2 |s_rho/s_e| terms) at most
      STDG_CHECK_CLOSE(r.e, e, 1e-8 * std::abs(e));
      STDG_CHECK(std::abs(r.residual) <= 1e-9 * std::abs(st.p));
      total_it += r.iterations;
      ++n;
      // far hints (both sides, 30 % of |e|) still converge to the same root
      for (double f : {-0.3, 0.3}) {
        const inverse_result r2 = eos.solve_energy(rho, st.p, e * (1 + f));
        STDG_CHECK(r2.converged);
        STDG_CHECK_CLOSE(r2.e, e, 1e-8 * std::abs(e));
      }
      STDG_CHECK_CLOSE(eos.internal_energy(rho, st.p), e, 1e-8 * std::abs(e));
    }
    std::printf("  inverse: mean iterations %.2f\n", static_cast<double>(total_it) / n);
    STDG_CHECK(static_cast<double>(total_it) / n < 10);
  }
  // unsolvable: negative density / non-finite pressure
  const entropy_eos eos(T().liquid3->view());
  STDG_CHECK(!eos.solve_energy(-1.0, 1e6).converged);
  STDG_CHECK(!eos.solve_energy(900.0, std::numeric_limits<double>::quiet_NaN()).converged);
  STDG_CHECK(std::isnan(eos.internal_energy(-1.0, 1e6)));
}

STDG_TEST(no_allocation_in_evaluation) {
  const entropy_eos eos(T().liquid3->view());
  std::mt19937 g(1);
  std::vector<std::array<real, 2>> pts;
  for (int k = 0; k < 50; ++k) pts.push_back(sample(T().liquid3->patches[static_cast<std::size_t>(k) % 3], g));
  const long before = g_allocs.load();
  double acc = 0;
  for (const auto& [rho, e] : pts) {
    const auto s = eos.state<real>(rho, e);
    const auto c = eos.state<cplx>(cplx(rho, 1e-30), cplx(e, 0));
    const auto r = eos.solve_energy(rho, s.p);
    acc += s.p + c.p.real() + r.e + eos.pressure(rho, e).p_ee;
  }
  STDG_CHECK(g_allocs.load() == before);
  STDG_CHECK(std::isfinite(acc));
}

int main() { return stdg::test::run_all(); }

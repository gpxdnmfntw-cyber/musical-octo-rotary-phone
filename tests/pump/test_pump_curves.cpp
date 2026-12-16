// Homologous curves: table, Suter mapping, Chebyshev fit (WP-PUMP, #82).

#include <cmath>
#include <cstdio>
#include <limits>
#include <numbers>
#include <random>
#include <utility>

#include "pump_cases.hpp"
#include "stdg/pump/homologous.hpp"
#include "stdg/pump/input_report.hpp"
#include "stdg/pump/pump.hpp"
#include "test_util.hpp"

using namespace stdg;
using namespace stdg::pump;
namespace tc = stdg::pump::test_cases;
constexpr real eps = std::numeric_limits<real>::epsilon();
constexpr real pi = std::numbers::pi;

STDG_TEST(synthetic_table_octant_boundaries_agree) {
  const auto d = tc::synthetic_tables();
  STDG_CHECK(d.head.points().size() == 88);
  STDG_CHECK(d.torque.points().size() == 88);
  // Shared boundary points (12 per quantity: 8 octant boundaries plus the 4 axis points)
  // are generated from the same (a, v), so they carry identical values.
  STDG_CHECK(d.head.boundary_mismatch() == 0.0);
  STDG_CHECK(d.torque.boundary_mismatch() == 0.0);
  STDG_CHECK(!d.head.provenance.empty());
  // Rated point: h = beta = 1 at a = v = 1, W = 1/2.
  STDG_CHECK(d.head.w(std::sqrt(0.5), std::sqrt(0.5)) == 0.5);
  STDG_CHECK(d.torque.w(std::sqrt(0.5), std::sqrt(0.5)) == 0.5);
  // The closed-form characteristic itself has W(pi/4) = 1/2 up to the round-off of e_0.
  STDG_CHECK(std::abs(tc::synthetic_head().w_theta(pi / 4) - 0.5) <= 16 * eps);
  STDG_CHECK(std::abs(tc::synthetic_torque().w_theta(pi / 4) - 0.5) <= 16 * eps);
}

STDG_TEST(input_contracts) {
  const auto d = tc::synthetic_tables();
  // M must be a positive multiple of 4 (ADR 0031 section 2).
  for (std::size_t M : {0ul, 2ul, 6ul, 30ul, 129ul}) {
    bool threw = false;
    try {
      (void)fit_table(d.head, M);
    } catch (const contract_violation&) {
      threw = true;
    }
    STDG_CHECK(threw);
  }
  // Non-finite or zero (c, s) is rejected before any table lookup (it used to read past the
  // end of the abscissae through std::upper_bound).
  const real nan = std::numeric_limits<real>::quiet_NaN();
  const real inf = std::numeric_limits<real>::infinity();
  for (auto [c, s] : {std::pair{nan, 0.5}, std::pair{0.5, nan}, std::pair{inf, 0.0}, std::pair{0.0, 0.0}}) {
    bool threw = false;
    try {
      (void)d.head.w(c, s);
    } catch (const contract_violation&) {
      threw = true;
    }
    STDG_CHECK(threw);
  }
}

STDG_TEST(fit_is_exact_for_trigonometric_polynomials) {
  // Degree-(M-1) trigonometric polynomial is reproduced from 2M samples (sine coefficient
  // o_M is not determined by the samples, cosine e_M is).
  std::mt19937 rng(7);
  std::uniform_real_distribution<real> U(-1, 1);
  const std::size_t deg = 11;
  std::vector<real> e(deg + 2, 0.0), o(deg, 0.0);
  for (std::size_t n = 0; n <= deg; ++n) e[n] = U(rng) / static_cast<real>(1 + n);
  for (std::size_t n = 1; n <= deg; ++n) o[n - 1] = U(rng) / static_cast<real>(1 + n);
  const auto ref = HomologousCurve::from_trigonometric(e, o);
  real err = 0, scale = 0;
  for (std::size_t M : {deg + 1, deg + 5, 64ul}) {
    const auto f = HomologousCurve::fit([&](real c, real s) { return ref.w(c, s); }, M);
    for (std::size_t n = 0; n <= M; ++n) {
      const real en = n < e.size() ? e[n] : 0.0;
      err = std::max(err, std::abs(f.cosine()[n] - en));
      scale = std::max(scale, std::abs(en));
    }
    for (std::size_t n = 1; n < M; ++n) {
      const real on = n <= o.size() ? o[n - 1] : 0.0;
      err = std::max(err, std::abs(f.sine()[n - 1] - on));
    }
  }
  std::printf("  trigonometric exactness: max coefficient error %.2e\n", err);
  // Round-off of a DCT-I of length M+1 (M <= 64) and of the recurrence: M eps per coefficient.
  STDG_CHECK(err <= 64 * 64 * eps * (1 + scale));
  // Values against the closed trigonometric form.
  real verr = 0, derr = 0;
  for (int k = 0; k < 997; ++k) {
    const real th = -pi + 2 * pi * k / 997.0;
    real w = 0, dw = 0;
    for (std::size_t n = 0; n < e.size(); ++n) {
      w += e[n] * std::cos(static_cast<real>(n) * th);
      dw -= static_cast<real>(n) * e[n] * std::sin(static_cast<real>(n) * th);
    }
    for (std::size_t n = 1; n <= o.size(); ++n) {
      w += o[n - 1] * std::sin(static_cast<real>(n) * th);
      dw += static_cast<real>(n) * o[n - 1] * std::cos(static_cast<real>(n) * th);
    }
    verr = std::max(verr, std::abs(ref.w_theta(th) - w));
    derr = std::max(derr, std::abs(ref.dw_dtheta(th) - dw));
  }
  std::printf("  value / d/dtheta vs closed form: %.2e / %.2e\n", verr, derr);
  STDG_CHECK(verr <= 1e3 * eps);
  STDG_CHECK(derr <= 1e4 * eps);
}

STDG_TEST(fit_accuracy_against_the_synthetic_table) {
  const auto d = tc::synthetic_tables();
  std::printf("  M     head max/rms        torque max/rms      rated residual head/torque\n");
  real eh64 = 0, eb64 = 0, eh1024 = 0, eb1024 = 0;
  const real r = std::sqrt(0.5);
  for (std::size_t M : {16ul, 32ul, 64ul, 128ul, 256ul, 512ul, 1024ul}) {
    const auto fh = fit_table(d.head, M), fb = fit_table(d.torque, M);
    const real rh = fh.curve.w(r, r) - 0.5, rb = fb.curve.w(r, r) - 0.5;
    std::printf("  %-4zu  %.3e %.3e   %.3e %.3e   %.1e %.1e\n", M, fh.max_error, fh.rms_error,
                fb.max_error, fb.rms_error, rh, rb);
    // pi/4 is a sample angle (4 | M) and the table holds W = 1/2 there: the fit passes
    // through the rated point up to the round-off of the DCT-I of length M+1 (M eps).
    STDG_CHECK(std::abs(rh) <= static_cast<real>(M) * eps);
    STDG_CHECK(std::abs(rb) <= static_cast<real>(M) * eps);
    if (M == 64) { eh64 = fh.max_error; eb64 = fb.max_error; }
    if (M == 1024) { eh1024 = fh.max_error; eb1024 = fb.max_error; }
  }
  // The table interpolant is continuous with a derivative jump at every table point, so the
  // trigonometric interpolant converges algebraically there (T6 §11 item 10); with a kink at
  // every table point the observed rate is about one. The kinks of a smooth characteristic
  // sampled at step 0.1 are small (derivative jumps O(0.1 |W''|)), and below M = 64 the
  // sample spacing pi/M does not resolve the table spacing (88 points, about 0.07 rad), so the
  // error is pre-asymptotic there and not monotone; the order is measured from M = 64 on.
  const real oh = std::log(eh64 / eh1024) / std::log(16.0), ob = std::log(eb64 / eb1024) / std::log(16.0);
  std::printf("  observed order M=64..1024: head %.2f, torque %.2f\n", oh, ob);
  STDG_CHECK(oh >= 1.0);
  STDG_CHECK(ob >= 1.0);
}

STDG_TEST(input_report_at_M_and_2M) {
  const auto d = tc::synthetic_tables();
  // Operating point of the DCD (91.7 % flow at rated speed), as an example.
  const InputReport rep = input_report(d, 128, tc::rated(), 1.0, 0.917);
  std::printf("%s", rep.format().c_str());
  STDG_CHECK(rep.fits[0].M == 128 && rep.fits[1].M == 256);
  for (const auto& f : rep.fits) {
    STDG_CHECK(std::abs(f.head_rated_residual) <= static_cast<real>(f.M) * eps);
    STDG_CHECK(std::abs(f.torque_rated_residual) <= static_cast<real>(f.M) * eps);
  }
  // The fits approximate the closed-form characteristic within the table interpolation
  // error (linear interpolation at step 0.1, |W''| = O(10): 0.1^2/8 * 10 ~ 1e-2) plus the
  // fit error at the table points.
  const real th = std::atan2(0.917, 1.0), r2 = 1 + 0.917 * 0.917;
  const real h_exact = r2 * tc::synthetic_head().w_theta(th);
  std::printf("  closed form: h(1, 0.917) = %.6f\n", h_exact);
  STDG_CHECK(std::abs(rep.fits[1].head_ratio - h_exact) <= 2e-2 + 2 * rep.fits[1].head_max_error);
  // The head falls with flow at the operating point (ADR 0023 section 3).
  STDG_CHECK(rep.fits[0].head_slope < 0 && rep.fits[1].head_slope < 0);
  STDG_CHECK(rep.admissibility.admissible());
}

STDG_TEST(suter_form_is_periodic_and_continuous) {
  const PumpModel m = tc::model();
  const auto& W = m.head_curve;
  // Periodicity: the representation uses (c, s) only; theta and theta + 2 pi give the same
  // point up to the rounding of cos/sin.
  real per = 0;
  for (int k = 0; k < 360; ++k) {
    const real th = -pi + 2 * pi * k / 360.0;
    per = std::max(per, std::abs(W.w_theta(th) - W.w_theta(th + 2 * pi)));
  }
  std::printf("  periodicity defect %.2e\n", per);
  STDG_CHECK(per <= 1e5 * eps);  // |dW/dtheta| <= sum n |coeff| ~ 1e2, angle rounding ~ 1e-15
  // Continuity through the octant boundaries theta = j pi/4 and the seam theta = +-pi:
  // the jump over a gap 2 delta shrinks linearly with delta.
  for (int j = -4; j <= 4; ++j) {
    const real tb = j * pi / 4;
    const real j1 = std::abs(W.w_theta(tb + 1e-4) - W.w_theta(tb - 1e-4));
    const real j2 = std::abs(W.w_theta(tb + 1e-6) - W.w_theta(tb - 1e-6));
    STDG_CHECK(j2 <= 0.011 * j1 + 1e3 * eps);
  }
  // r^2 W vanishes quadratically at the origin (C^1 with zero gradient): H/(H_R r^2) bounded.
  real mx = 0;
  for (int k = 0; k < 64; ++k) {
    const real th = 2 * pi * k / 64.0, r = 1e-7;
    mx = std::max(mx, std::abs(m.head(r * std::cos(th), r * std::sin(th))) / (m.rated.head * r * r));
  }
  STDG_CHECK(mx <= 4.0);  // bound on max |W_H| of the synthetic data plus the fit error
  STDG_CHECK(m.head(0.0, 0.0) == 0.0);
  // Rated point.
  std::printf("  h(1,1) = %.6f, beta(1,1) = %.6f\n", m.head(1.0, 1.0) / m.rated.head,
              m.hydraulic_torque(1.0, 1.0, m.rated.density) / m.rated.torque);
}

STDG_TEST(second_law_admissibility_of_the_data) {
  PumpModel m = tc::model();
  const auto a = m.admissibility();
  std::printf("  eta_R = %.3f: min (W_B cos - eta W_H sin) = %.4f at theta = %.3f\n",
              m.rated.efficiency(), a.min_value, a.theta_min);
  STDG_CHECK(a.admissible());
  // eta_R > 1 violates it at the rated point itself: there W_H = W_B = 1/2, so
  // W_B cos - eta_R W_H sin = (1 - eta_R)/(2 sqrt 2) < 0.
  m.rated.torque = m.rated.density * m.gravity * m.rated.head * m.rated.flow / (1.02 * m.rated.speed);
  const auto b = m.admissibility();
  std::printf("  eta_R = %.3f: min = %.4f at theta = %.3f\n", m.rated.efficiency(), b.min_value,
              b.theta_min);
  STDG_CHECK(!b.admissible());
}

int main() { return stdg::test::run_all(); }

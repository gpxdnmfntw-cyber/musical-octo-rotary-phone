// Homologous curves: table, Suter mapping, Chebyshev fit (WP-PUMP, #82).

#include <cmath>
#include <cstdio>
#include <limits>
#include <numbers>
#include <random>

#include "pump_cases.hpp"
#include "stdg/pump/homologous.hpp"
#include "stdg/pump/pump.hpp"
#include "test_util.hpp"

using namespace stdg;
using namespace stdg::pump;
namespace tc = stdg::pump::test_cases;
constexpr real eps = std::numeric_limits<real>::epsilon();
constexpr real pi = std::numbers::pi;

STDG_TEST(table_reads_and_octant_boundaries_agree) {
  const auto d = read_homologous_tables(tc::data_file());
  STDG_CHECK(d.head.points().size() == 88);
  STDG_CHECK(d.torque.points().size() == 88);
  // Shared boundary points (12 per quantity: 8 octant boundaries plus the 4 axis points)
  // carry identical values in the source.
  STDG_CHECK(d.head.boundary_mismatch() == 0.0);
  STDG_CHECK(d.torque.boundary_mismatch() == 0.0);
  STDG_CHECK(!d.head.provenance.empty());
  // Rated point: h = beta = 1 at a = v = 1, W = 1/2.
  STDG_CHECK(d.head.w(std::sqrt(0.5), std::sqrt(0.5)) == 0.5);
  STDG_CHECK(d.torque.w(std::sqrt(0.5), std::sqrt(0.5)) == 0.5);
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

STDG_TEST(fit_accuracy_against_the_table) {
  const auto d = read_homologous_tables(tc::data_file());
  std::printf("  M     head max/rms        torque max/rms\n");
  real eh16 = 0, eb16 = 0, eh256 = 0, eb256 = 0;
  for (std::size_t M : {16ul, 32ul, 64ul, 128ul, 256ul}) {
    const auto fh = fit_table(d.head, M), fb = fit_table(d.torque, M);
    std::printf("  %-4zu  %.3e %.3e   %.3e %.3e\n", M, fh.max_error, fh.rms_error, fb.max_error,
                fb.rms_error);
    if (M == 16) { eh16 = fh.max_error; eb16 = fb.max_error; }
    if (M == 256) { eh256 = fh.max_error; eb256 = fb.max_error; }
  }
  // The table interpolant is continuous with a derivative jump at every table point, so the
  // trigonometric interpolant converges at first order there (algebraic, T6 §11 item 10).
  const real oh = std::log(eh16 / eh256) / std::log(16.0), ob = std::log(eb16 / eb256) / std::log(16.0);
  std::printf("  observed order M=16..256: head %.2f, torque %.2f\n", oh, ob);
  STDG_CHECK(oh >= 1.0);
  STDG_CHECK(ob >= 1.0);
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
  STDG_CHECK(mx <= 4.0);  // max |W_H| of the data is 3.29/2 + fit error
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
  // eta_R = 1 (no rated losses) violates it near the rated point: dissipation must be > 0.
  m.rated.torque = m.rated.density * m.gravity * m.rated.head * m.rated.flow / m.rated.speed;
  const auto b = m.admissibility();
  std::printf("  eta_R = %.3f: min = %.4f at theta = %.3f\n", m.rated.efficiency(), b.min_value,
              b.theta_min);
  STDG_CHECK(!b.admissible());
}

int main() { return stdg::test::run_all(); }

// Self-tests: error norms / convergence utilities, hydrostatic and acoustic references (WP L1-V).
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <vector>

#include "stdg/cheb/runtime.hpp"
#include "stdg/verify/verify.hpp"
#include "test_util.hpp"

using namespace stdg::verify;

namespace {
constexpr double kPi = 3.14159265358979323846;

// Interpolate f on [a,b] at N+1 CGL nodes -> Chebyshev coefficients.
std::vector<double> interpolate(double a, double b, std::size_t N, double (*f)(double)) {
  std::vector<double> xi(N + 1), v(N + 1), c(N + 1);
  stdg::cheb::cgl_nodes(N, xi);
  for (std::size_t k = 0; k <= N; ++k) v[k] = f(0.5 * (a + b) + 0.5 * (b - a) * xi[k]);
  stdg::cheb::values_to_coeffs(v, c);
  return c;
}
double fsin(double s) { return std::sin(3 * s + 0.2); }
}  // namespace

STDG_TEST(norms_exact_known_values) {
  // e(s) = s on [0,1]: L1 = 1/2, L2 = 1/sqrt 3, Linf = 1; split in 3 elements
  ErrorAccumulator<> acc;
  acc.add_error(0.0, 0.25, [](double s) { return s; });
  acc.add_error(0.25, 0.5, [](double s) { return s; });
  acc.add_error(0.5, 1.0, [](double s) { return s; });
  const auto n = acc.result();
  STDG_CHECK_CLOSE(n.l1, 0.5, 1e-14);
  STDG_CHECK_CLOSE(n.l2, 1 / std::sqrt(3.0), 1e-14);
  STDG_CHECK_CLOSE(n.linf, 1.0, 1e-15);
  STDG_CHECK_CLOSE(n.measure, 1.0, 1e-15);
  // |sin|: L1 over [0,pi] = 2
  ErrorAccumulator<> a2;
  a2.add_error(0.0, kPi, [](double s) { return std::sin(s); });
  STDG_CHECK_CLOSE(a2.result().l1, 2.0, 1e-12);
  STDG_CHECK_CLOSE(a2.result().l2, std::sqrt(kPi / 2), 1e-13);
}

STDG_TEST(convergence_rate_of_interpolation_is_N_plus_1) {
  for (std::size_t N : {2u, 3u, 4u, 5u}) {
    std::vector<double> h, e1, e2, ei;
    for (int n : {4, 8, 16, 32}) {
      ErrorAccumulator<> acc;
      for (int i = 0; i < n; ++i) {
        const double a = static_cast<double>(i) / n, b = static_cast<double>(i + 1) / n;
        const auto c = interpolate(a, b, N, fsin);
        acc.add(a, b, c, fsin);
      }
      const auto r = acc.result();
      h.push_back(1.0 / n);
      e1.push_back(r.l1);
      e2.push_back(r.l2);
      ei.push_back(r.linf);
    }
    const auto p = pairwise_orders(h, e2);
    std::printf("  N=%zu: L2 orders %.3f %.3f %.3f, fit L1/L2/Linf %.3f %.3f %.3f\n", N, p[0], p[1], p[2],
                fitted_order(h, e1), fitted_order(h, e2), fitted_order(h, ei));
    const double expect = static_cast<double>(N) + 1;
    STDG_CHECK(order_verdict(h, e1, expect).pass);
    STDG_CHECK(order_verdict(h, e2, expect).pass);
    // the maximum norm of an interpolation error is not asymptotically monotone (the
    // location of the maximum moves between levels): lower bound only
    STDG_CHECK(order_verdict(h, ei, expect, false).pass);
  }
}

STDG_TEST(observed_order_helpers) {
  const std::vector<double> h{0.4, 0.2, 0.1}, e{16.0, 4.0, 1.0};
  const auto p = pairwise_orders(h, e);
  STDG_CHECK_CLOSE(p[0], 2.0, 1e-14);
  STDG_CHECK_CLOSE(p[1], 2.0, 1e-14);
  STDG_CHECK_CLOSE(fitted_order(h, e), 2.0, 1e-13);
  STDG_CHECK(!order_verdict(h, e, 3.0).pass);   // clean order 2 does not confirm 3
  STDG_CHECK(order_verdict(h, e, 2.0).pass);
  STDG_CHECK(order_verdict(h, e, 1.5, false).pass);   // one-sided: superconvergence accepted
  STDG_CHECK(!order_verdict(h, e, 1.5, true).pass);   // two-sided: too good is flagged
  // errors with an O(h) correction: observed orders approach 3 from below
  std::vector<double> h2{0.4, 0.2, 0.1, 0.05}, e2;
  for (double hh : h2) e2.push_back(std::pow(hh, 3) * (1 + 4 * hh));
  STDG_CHECK(order_verdict(h2, e2, 3.0).pass);
  STDG_CHECK(!order_verdict(h2, e2, 2.0).pass);
  // round-off bound is n*u*scale to first order
  STDG_CHECK_CLOSE(roundoff_bound(100, 2.0), 100 * 0.5 * 2.220446049250313e-16 * 2.0, 1e-27);
}

STDG_TEST(hydrostatic_states_satisfy_momentum_balance) {
  // dp/ds = rho g_t with g_t = -g z'(s) = -dPhi/ds; elevation z(s) = 0.4 s + 0.3 sin(2 pi s)
  const double g = 9.81;
  auto Phi = [&](double s) { return g * (0.4 * s + 0.3 * std::sin(2 * kPi * s)); };
  auto gt = [&](double s) { return -g * (0.4 + 0.6 * kPi * std::cos(2 * kPi * s)); };
  const IsothermalAtmosphere iso{287.0, 300.0, 1e5, 0.0};
  IsentropicAtmosphere ise;
  ise.eos = StiffenedGas{4.4, 6e8, 0};
  ise.rho_ref = 1000;
  ise.p_ref = 1e7;
  ise.Phi_ref = 0;
  const IsentropicAtmosphere ideal_ise{StiffenedGas::ideal(1.4), 1.2, 1e5, 0.0};
  for (double s : {0.1, 0.35, 0.6, 0.93}) {
    const double h = 1e-5;
    auto dp = [&](auto&& atm) {
      return (atm.state(Phi(s + h)).p - atm.state(Phi(s - h)).p) / (2 * h);
    };
    for (double scale : {1.0}) {
      const auto w1 = iso.state(Phi(s));
      STDG_CHECK_CLOSE(dp(iso), w1.rho * gt(s), 1e-6 * std::abs(w1.rho * gt(s)) * scale);
      const auto w2 = ise.state(Phi(s));
      STDG_CHECK_CLOSE(dp(ise), w2.rho * gt(s), 1e-6 * std::abs(w2.rho * gt(s)));
      const auto w3 = ideal_ise.state(Phi(s));
      STDG_CHECK_CLOSE(dp(ideal_ise), w3.rho * gt(s), 1e-6 * std::abs(w3.rho * gt(s)));
      // isentropic: P rho^-gamma constant
      STDG_CHECK_CLOSE(ideal_ise.eos.adiabat(w3.rho, w3.p) / ideal_ise.eos.adiabat(1.2, 1e5), 1.0, 1e-13);
      STDG_CHECK_CLOSE(ise.eos.adiabat(w2.rho, w2.p) / ise.eos.adiabat(1000, 1e7), 1.0, 1e-12);
      // isothermal: p/rho = R T
      STDG_CHECK_CLOSE(w1.p / w1.rho, 287.0 * 300.0, 1e-8);
    }
  }
}

STDG_TEST(polynomial_rest_state_balance) {
  PolynomialRest<4> r;
  r.L = 2.0;
  r.g_t = -9.81 * std::sin(0.3);
  r.p_ref = 2e5;
  r.rho_coeffs = {1.2, 0.05, -0.03, 0.01};
  STDG_CHECK_CLOSE(r.p(0.0), 2e5, 1e-9);
  for (double s : {0.0, 0.4, 1.1, 2.0}) {
    const double h = 1e-5;
    const double dp = (r.p(s + h) - r.p(s - h)) / (2 * h);
    STDG_CHECK_CLOSE(dp, r.rho(s) * r.g_t, 1e-6 * std::abs(r.rho(s) * r.g_t));
    STDG_CHECK(r.rho(s) > 0);
  }
}

namespace {
struct AcousticResidual {
  double pde1 = 0, pde2 = 0, scale1 = 0, scale2 = 0;
};
template <class Sol, class AreaFn>
AcousticResidual acoustic_pde(const Sol& sol, AreaFn area, double rho0, double c0, double s, double t) {
  // p_t + rho0 c0^2 (u_s + A'/A u) = 0 ; rho0 u_t + p_s = 0 with central differences
  const double h = 1e-5, ht = 1e-7;
  auto P = [&](double ss, double tt) { return sol.at(ss, tt).p; };
  auto U = [&](double ss, double tt) { return sol.at(ss, tt).u; };
  const double pt = (P(s, t + ht) - P(s, t - ht)) / (2 * ht);
  const double ps = (P(s + h, t) - P(s - h, t)) / (2 * h);
  const double ut = (U(s, t + ht) - U(s, t - ht)) / (2 * ht);
  const double us = (U(s + h, t) - U(s - h, t)) / (2 * h);
  const double dA = (area(s + h) - area(s - h)) / (2 * h) / area(s);
  AcousticResidual r;
  r.pde1 = pt + rho0 * c0 * c0 * (us + dA * U(s, t));
  r.pde2 = rho0 * ut + ps;
  r.scale1 = std::abs(pt) + std::abs(rho0 * c0 * c0 * us) + 1e-30;
  r.scale2 = std::abs(rho0 * ut) + std::abs(ps) + 1e-30;
  return r;
}
}  // namespace

STDG_TEST(acoustic_area_step) {
  const AcousticAreaStep a{1.2, 340.0, 1.0, 3.0, {1.0, 0.0, 0.002}};
  STDG_CHECK_CLOSE(a.reflection(), -0.5, 1e-15);
  STDG_CHECK_CLOSE(a.transmission(), 0.5, 1e-15);
  // energy flux conservation: R^2 + (A2/A1) T^2 = 1
  STDG_CHECK_CLOSE(a.reflection() * a.reflection() + a.A2 / a.A1 * a.transmission() * a.transmission(), 1.0, 1e-15);
  // interface: p and A u continuous at s = 0 for all t
  for (double t : {-0.004, -0.001, 0.0, 0.0007, 0.003}) {
    const auto l = a.at(-1e-12, t), r = a.at(1e-12, t);
    STDG_CHECK_CLOSE(l.p, r.p, 1e-9);
    STDG_CHECK_CLOSE(a.A1 * l.u, a.A2 * r.u, 1e-9 / (1.2 * 340.0));
  }
  // PDE (constant area on each side) away from the step
  auto area = [&](double s) { return s < 0 ? a.A1 : a.A2; };
  for (auto [s, t] : {std::pair{-0.5, 0.0013}, std::pair{-0.3, 0.0021}, std::pair{0.4, 0.0016}, std::pair{0.2, 0.0007}}) {
    const auto r = acoustic_pde(a, area, a.rho0, a.c0, s, t);
    STDG_CHECK(std::abs(r.pde1) <= 1e-5 * r.scale1);
    STDG_CHECK(std::abs(r.pde2) <= 1e-5 * r.scale2);
  }
  // incident pulse far from the step travels at c0 (peak position)
  // transmitted peak: at s = 0.34 the pulse maximum arrives at t = s/c0, amplitude T
  STDG_CHECK_CLOSE(a.at(0.34, 0.34 / 340.0).p, a.transmission(), 1e-12);
}

STDG_TEST(acoustic_cone) {
  const AcousticCone cone{1.2, 340.0, 0.5, 1.0, {1.0, 0.003, 0.0008}, {0.3, 0.012, 0.001}};
  auto area = [&](double s) { return cone.area(s); };
  for (auto [s, t] : {std::pair{0.8, 0.0035}, std::pair{1.5, 0.0072}, std::pair{2.3, 0.0091}, std::pair{1.1, 0.0102}}) {
    const auto r = acoustic_pde(cone, area, cone.rho0, cone.c0, s, t);
    STDG_CHECK(std::abs(r.pde1) <= 1e-5 * r.scale1);
    STDG_CHECK(std::abs(r.pde2) <= 1e-5 * r.scale2);
  }
  // far-field limit: u -> p/(rho0 c0) for the outgoing wave (u from F/(c s) term dominates)
  const AcousticCone out{1.2, 340.0, 0.5, 1.0, {1.0, 0.5, 0.0008}, {0, 0, 1}};
  const auto w = out.at(170.0, 0.5 + 170.0 / 340.0);
  STDG_CHECK_CLOSE(w.u * out.rho0 * out.c0 / w.p, 1.0, 2e-3);  // O(1/(k s)) near-field correction
}

STDG_TEST(standing_mode_and_energy) {
  const AcousticStandingMode a{1.2, 340.0, 2.0, 3.0, 0.01, 8};
  auto area = [&](double) { return a.A; };
  for (auto [s, t] : {std::pair{0.3, 0.0011}, std::pair{1.7, 0.0042}, std::pair{2.9, 0.0107}}) {
    const auto r = acoustic_pde(a, area, a.rho0, a.c0, s, t);
    STDG_CHECK(std::abs(r.pde1) <= 1e-5 * r.scale1);
    STDG_CHECK(std::abs(r.pde2) <= 1e-5 * r.scale2);
  }
  // energy constant in time: trapezoid on a periodic grid is exact for these trig polynomials
  for (double t : {0.0, 0.0007, 0.0031, 0.0123}) {
    const int n = 64;  // > 2 * 2m + 1 points per period
    double E = 0;
    for (int i = 0; i < n; ++i) E += a.energy_density(a.at(a.L * i / n, t)) * a.L / n;
    STDG_CHECK_CLOSE(E, a.energy(), 1e-14 * a.energy());
  }
}

STDG_TEST(water_hammer_exact) {
  const StiffenedGas water{4.4, 6e8, 0};
  // Mach 6e-4 water hammer: velocity behind the front is exactly zero, front speed from mass
  const double c = water.sound_speed(1000, 1e6);
  const WaterHammer wh(water, 1000, 1e6, 6e-4 * c);
  STDG_CHECK_CLOSE(wh.mach(), 6e-4, 1e-15);
  const double S = wh.front_speed();
  STDG_CHECK(S > 0);
  const double t = 0.01;
  const auto behind = wh.state(0.5 * S * t, t), ahead = wh.state(2 * S * t, t);
  STDG_CHECK(behind.u == 0.0 || std::abs(behind.u) < 1e-9);
  STDG_CHECK_CLOSE(behind.p - 1e6, wh.exact_dp(), 1e-6);
  STDG_CHECK_CLOSE(ahead.u, -6e-4 * c, 1e-12);
  STDG_CHECK_CLOSE(ahead.p, 1e6, 0);
  // Rankine-Hugoniot at the front: S [rho] = [rho u], S [rho u] = [rho u^2 + p]
  STDG_CHECK_CLOSE(S * (behind.rho - ahead.rho), behind.rho * behind.u - ahead.rho * ahead.u,
                   1e-6 * wh.initial().rho * 6e-4 * c);
  STDG_CHECK_CLOSE(S * (behind.rho * behind.u - ahead.rho * ahead.u),
                   (behind.p - ahead.p) - ahead.rho * ahead.u * ahead.u, 1e-6 * wh.joukowsky_dp());
  // Joukowsky limit with first correction (gamma+1)/4 M: the coefficient converges
  auto coeff = [&](double M) {
    const WaterHammer w(water, 1000, 1e6, M * c);
    return (w.exact_dp() / w.joukowsky_dp() - 1) / M;
  };
  const double lim = (4.4 + 1) / 4;
  const double e1 = std::abs(coeff(4e-3) - lim), e2 = std::abs(coeff(2e-3) - lim), e3 = std::abs(coeff(1e-3) - lim);
  std::printf("  Joukowsky correction coefficient errors %.3e %.3e %.3e (limit %.4f)\n", e1, e2, e3, lim);
  STDG_CHECK(e2 < 0.6 * e1 && e3 < 0.6 * e2);  // O(M) convergence: halves with M
}

int main() { return stdg::test::run_all(); }
